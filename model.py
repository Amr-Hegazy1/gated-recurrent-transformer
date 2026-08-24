"""
GRT (Gated Recurrent Transformer): a recurrent-depth transformer built on the nanoGPT backbone.

The forward pass is organised as prelude -> shared core -> coda:

- Token and positional embeddings.
- Prelude blocks, applied once, producing the anchor h_pre.
- A shared core applied R times. At every step the current state is perturbed
  with Gaussian noise, concatenated with h_pre, projected back to d, passed
  through the shared blocks, and blended into the residual stream by an
  elementwise gate.
- Coda blocks, final layernorm, LM head.
"""

from __future__ import annotations

import math
import inspect
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
from torch.nn import functional as F


class LayerNorm(nn.Module):
    """LayerNorm with an optional bias (PyTorch doesn't support bias=False)."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)


@dataclass
class GPTConfig:
    # model sizes
    block_size: int
    vocab_size: int
    n_layer: int          # blocks inside the shared recurrent core
    n_head: int
    n_embd: int

    # prelude / coda depth (0 for a plain dense model)
    n_layers_prelude: int = 1
    n_layers_coda: int = 1

    # recurrent update ────────────────────────────────────────────────────────
    # prelude_injection: concatenate h_pre with the current state and project
    #   back to n_embd before the shared blocks (Eq. 1 in the paper).
    #   False -> the shared blocks consume the current state directly.
    prelude_injection: bool = True
    # gating: blend the block output into the residual stream with the
    #   elementwise gate (Eq. 3). False -> the block output replaces the state.
    gating: bool = True
    gate_temperature: float = 1.0
    # gate_init_bias: bias of the final gate projection. +4 puts the gate at
    #   ~0.98 at initialisation, so the copy branch dominates early in training.
    gate_init_bias: float = 4.0

    # noise ───────────────────────────────────────────────────────────────────
    # Standard deviation of both the state noise eps_x and the gate noise
    # eps_g. Applied during training only.
    noise_std: float = 0.1
    # noise_first_step_only: inject noise at recurrence step 0 only, i.e. as a
    #   stochastic initialisation rather than a per-step perturbation.
    noise_first_step_only: bool = False

    # regularization
    dropout: float = 0.0
    bias: bool = False

    @classmethod
    def from_checkpoint_args(cls, model_args: dict) -> "GPTConfig":
        """Build a config from a checkpoint's ``model_args``, dropping keys
        that this version of the model no longer defines."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in model_args.items() if k in known})


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        self.block_size = config.block_size

        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            mask = torch.tril(torch.ones(config.block_size, config.block_size))
            self.register_buffer("bias", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight

        self.fixed_head = nn.ModuleList([Block(config) for _ in range(int(config.n_layers_prelude))])
        self.fixed_tail = nn.ModuleList([Block(config) for _ in range(int(config.n_layers_coda))])

        # W_proj: concatenates the (noised) state with the prelude anchor and
        # projects back to n_embd.
        if config.prelude_injection:
            self.recurrent_proj = nn.Linear(2 * config.n_embd, config.n_embd, bias=config.bias)
        else:
            self.recurrent_proj = None

        # Elementwise gate: a two-layer MLP over [LN(x), LN(h_pre)].
        if config.gating:
            self.gate_ln_x = LayerNorm(config.n_embd, bias=config.bias)
            self.gate_ln_h = LayerNorm(config.n_embd, bias=config.bias)
            self.gate = nn.Sequential(
                LayerNorm(2 * config.n_embd, bias=config.bias),
                nn.Linear(2 * config.n_embd, config.n_embd, bias=config.bias),
                nn.SiLU(),
                nn.Linear(config.n_embd, config.n_embd, bias=True),
            )
        else:
            self.gate_ln_x = None
            self.gate_ln_h = None
            self.gate = None

        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
            # Open the gate at initialisation (g ~ 0.98 for the default +4).
            if pn.endswith("gate.3.bias"):
                torch.nn.init.constant_(p, float(config.gate_init_bias))

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        n: int | None = None,
        return_gate_logits: bool = False,
    ):
        B, T = idx.size()
        if T > self.config.block_size:
            raise ValueError(f"Cannot forward sequence of length {T}, block_size is {self.config.block_size}")

        pos = torch.arange(T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        x = self.transformer.drop(x)

        for block in self.fixed_head:
            x = block(x)
        head_output = x.clone()

        recurrences = max(1, int(n) if n is not None else 1)

        gate_temperature = float(self.config.gate_temperature)
        if gate_temperature <= 0:
            gate_temperature = 1.0

        gate_logits_list: list[torch.Tensor] = []

        for step in range(recurrences):
            # noise_first_step_only suppresses both noise terms after step 0.
            apply_noise = not (self.config.noise_first_step_only and step > 0)
            noise_std = float(self.config.noise_std) if apply_noise else 0.0

            gate = None
            if self.gate is not None:
                gate_features = torch.cat([self.gate_ln_x(x), self.gate_ln_h(head_output)], dim=-1)
                gate_logits = (
                    self.gate(gate_features) / gate_temperature
                    + torch.randn_like(gate_features[..., :1]) * noise_std
                )
                gate = torch.sigmoid(gate_logits)
                if return_gate_logits:
                    gate_logits_list.append(gate_logits)

            out = (x + torch.randn_like(x) * noise_std) if noise_std > 0 else x
            if self.recurrent_proj is not None:
                out = self.recurrent_proj(torch.cat([out, head_output], dim=-1))

            for block in self.transformer.h:
                out = block(out)

            x = out if gate is None else gate * x + (1.0 - gate) * out

        for block in self.fixed_tail:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

        if return_gate_logits:
            stacked = torch.stack(gate_logits_list, dim=0) if gate_logits_list else None
            return logits, loss, stacked
        return logits, loss

    def configure_optimizers(self, weight_decay: float, learning_rate: float, betas: tuple[float, float], device_type: str):
        param_dict = {pn: p for pn, p in self.named_parameters() if p.requires_grad}
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = {"fused": True} if use_fused else {}
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")
        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter: int, dt: float, n_recurrences: int = 1) -> float:
        """
        Estimate model FLOPs utilization (MFU) against A100 BF16 peak (312 TFLOPS).

        The nanoGPT formula (6N + 12LHQ*T) treats every layer as unique and run
        once, which misses both the R-fold repetition of the shared blocks and
        the gate overhead.

        Per block per token (one multiply-add = 2 FLOPs):
          attention  : 6d^2 (QKV) + 4Td (scores + values) + 2d^2 (out proj)
          MLP        : 8d^2 (up) + 8d^2 (down)
          total      : 24d^2 + 4Td

        Per recurrence step, for the gated model:
          recurrent_proj  Linear(2d -> d) : 4d^2
          gate[1]         Linear(2d -> d) : 4d^2
          gate[3]         Linear(d  -> d) : 2d^2

        Effective layer count is L = p + R*n + c, multiplied by 3 for fwd+bwd.
        """
        cfg = self.config
        d = cfg.n_embd
        T = cfg.block_size
        p = len(self.fixed_head)
        n = cfg.n_layer
        c = len(self.fixed_tail)
        r = max(1, n_recurrences)
        L = p + r * n + c

        flops_per_token = L * (24 * d * d + 4 * T * d)
        if cfg.prelude_injection:
            flops_per_token += r * 4 * d * d
        if cfg.gating:
            flops_per_token += r * 6 * d * d

        flops_per_fwdbwd = flops_per_token * T * 3
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        flops_achieved = flops_per_iter / dt
        flops_promised = 312e12
        return flops_achieved / flops_promised

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None, n: int | None = None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond, n=n)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
