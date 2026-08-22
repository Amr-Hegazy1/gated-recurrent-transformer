"""
Run lm-evaluation-harness against recurrentGPT checkpoints (this repo).

Usage (from repo root):
    # install deps (example)
    pip install -U lm-eval torch tqdm tiktoken

    python scripts/lm_eval_recurrentgpt.py \
        --checkpoint out/ckpt.pt \
        --tasks hellaswag,arc_easy \
        --device cuda \
        --dtype bfloat16 \
        --recurrences 10

Notes
-----
- Exposes this repo's `model.GPT` as an lm-eval model via `TemplateLM`.
- Uses `data/<dataset>/meta.pkl` (character-level tokenizer) when available.
  Otherwise falls back to GPT-2 BPE via `tiktoken`.
- Supports:
    * loglikelihood
    * rolling loglikelihood (perplexity)
    * generate_until (for generative tasks)
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

# --- Make imports work whether lm-eval is installed or vendored ---
REPO_ROOT = Path(__file__).resolve().parent.parent

# If the repo vendors lm-eval-harness as a subdir, prefer that (no install needed).
VENDORED = REPO_ROOT / "lm-evaluation-harness"
if (VENDORED / "lm_eval").exists() and str(VENDORED) not in sys.path:
    sys.path.insert(0, str(VENDORED))

# Always add repo root for `import model`.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model import GPT, GPTConfig  # noqa: E402

try:
    from lm_eval import simple_evaluate  # type: ignore  # noqa: E402
    from lm_eval.api.model import TemplateLM  # type: ignore  # noqa: E402
    from lm_eval.utils import get_rolling_token_windows, make_disjoint_window  # type: ignore  # noqa: E402
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "Could not import lm-eval. Install it (`pip install lm-eval`) or vendor it as ./lm-evaluation-harness."
    ) from e

try:
    import tiktoken  # type: ignore  # noqa: E402
except Exception as e:  # pragma: no cover
    raise RuntimeError("Could not import tiktoken. Install it (`pip install tiktoken`).") from e


def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if torch.cuda.is_available() else torch.float32
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype}")
    return mapping[dtype]


def _load_checkpoint(ckpt_path: Path, device: torch.device, dtype: torch.dtype) -> tuple[GPT, dict]:
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    gptconf = GPTConfig.from_checkpoint_args(checkpoint["model_args"])
    model = GPT(gptconf)

    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k in list(state_dict.keys()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device=device, dtype=dtype)
    return model, checkpoint


def _build_tokenizer(meta_path: Optional[Path], dataset_name: Optional[str]):
    """
    Returns:
        encode(str)->list[int], decode(iter[int])->str, eot_id:int, tokenizer_name:str, vocab_size:int
    """
    if meta_path is not None and meta_path.exists():
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        stoi = meta["stoi"]
        itos = meta["itos"]
        vocab_size = meta.get("vocab_size", len(stoi))

        def encode(s: str, add_special_tokens: bool | None = None) -> list[int]:
            # char-level: unknown chars will KeyError (fail fast)
            return [stoi[c] for c in s]

        def decode(tokens: Iterable[int]) -> str:
            return "".join(itos[int(t)] for t in tokens)

        eot = stoi.get("<|endoftext|>", 0)
        name = f"recurrentgpt-meta-{dataset_name or meta_path.parent.name}"
        return encode, decode, eot, name, vocab_size

    enc = tiktoken.get_encoding("gpt2")

    def encode(s: str, add_special_tokens: bool | None = None) -> list[int]:
        return enc.encode(s, allowed_special={"<|endoftext|>"})

    def decode(tokens: Iterable[int]) -> str:
        return enc.decode(list(tokens))

    return encode, decode, enc.eot_token, "tiktoken-gpt2", enc.n_vocab


class RecurrentGPTLM(TemplateLM):
    """
    lm-eval wrapper for this repo's recurrentGPT.

    Key eval-time knob:
      - recurrences: how many recurrent refinement steps to run per forward pass (maps to model(..., n=...)).
    """

    def __init__(
        self,
        checkpoint_path: str,
        device: str | None = None,
        dtype: str | torch.dtype = "auto",
        max_gen_toks: int = 256,
        recurrences: Optional[int] = None,
        meta_path: Optional[str] = None,
        compile_model: bool = False,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = _resolve_dtype(dtype)
        self.max_gen_toks = int(max_gen_toks)

        ckpt_path = Path(checkpoint_path)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "ckpt.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

        self.model, checkpoint = _load_checkpoint(ckpt_path, self.device, self.dtype)

        if compile_model:
            # safe default: don't pass dynamic shapes; keeps compile simple
            self.model = torch.compile(self.model)  # type: ignore[assignment]

        config = checkpoint.get("config", {})
        dataset_name = config.get("dataset") if isinstance(config, dict) else None

        resolved_meta = Path(meta_path) if meta_path else None
        if resolved_meta is None and dataset_name:
            candidate = REPO_ROOT / "data" / dataset_name / "meta.pkl"
            resolved_meta = candidate if candidate.exists() else None

        self.encode, self.decode, self._eot_token_id, tok_name, vocab_size = _build_tokenizer(resolved_meta, dataset_name)
        self._tokenizer_name = f"{tok_name}-v{vocab_size}"
        self.max_length = int(self.model.config.block_size)
        self.vocab_size = vocab_size

        # If not provided, default to 1 recurrence (the model’s forward default).
        self.recurrences = int(recurrences) if recurrences is not None else 1
        if self.recurrences < 1:
            self.recurrences = 1

        # This model wrapper keeps batch_size=1 (no padding/token packing).
        self.batch_size = 1
        self._default_gen_kwargs = {"temperature": 1.0, "top_k": None, "top_p": None}

    @property
    def eot_token_id(self) -> int:
        return self._eot_token_id

    @property
    def tokenizer_name(self) -> str:
        return self._tokenizer_name

    def tok_encode(self, string: str, add_special_tokens: Optional[bool] = None, **_: object) -> list[int]:
        return self.encode(string, add_special_tokens)

    def tok_decode(self, tokens: Iterable[int]) -> str:
        return self.decode(tokens)

    def _autocast(self):
        if self.device.type == "cpu" or self.dtype == torch.float32:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def _model_logits(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Unifies different forward return shapes:
          - (logits, loss)
          - (logits, loss, extra)
          - (logits, None)
        """
        out = self.model(idx, targets=targets, n=self.recurrences)
        if isinstance(out, tuple):
            logits = out[0]
        else:
            logits = out
        return logits

    def _score_tokens(self, context_enc: list[int], continuation_enc: list[int]) -> tuple[float, bool]:
        if len(continuation_enc) == 0:
            return 0.0, True
        if len(continuation_enc) > self.max_length:
            raise ValueError(f"Continuation too long ({len(continuation_enc)} > {self.max_length}).")

        combined = context_enc + continuation_enc
        if len(combined) > self.max_length + 1:
            combined = combined[-(self.max_length + 1) :]

        input_tokens = combined[:-1]
        target_tokens = combined[1:]

        idx = torch.tensor(input_tokens, device=self.device, dtype=torch.long).unsqueeze(0)
        targets = torch.tensor(target_tokens, device=self.device, dtype=torch.long).unsqueeze(0)

        with torch.inference_mode():
            with self._autocast():
                logits = self._model_logits(idx, targets=targets)

        log_probs = F.log_softmax(logits, dim=-1)
        cont_len = len(continuation_enc)

        cont_logits = log_probs[:, -cont_len:, :]
        cont_target = torch.tensor(continuation_enc, device=self.device, dtype=torch.long).unsqueeze(0).unsqueeze(-1)

        token_logprobs = torch.gather(cont_logits, 2, cont_target).squeeze(-1)
        total_logprob = float(token_logprobs.sum().item())

        greedy = bool((cont_logits.argmax(dim=-1) == cont_target.squeeze(-1)).all().item())
        return total_logprob, greedy

    # TemplateLM calls into this for loglikelihood.
    def _loglikelihood_tokens(
        self,
        requests: list[tuple[tuple[str, str], list[int], list[int]]],
        disable_tqdm: bool = False,
        **_: object,
    ) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        iterator = requests if disable_tqdm else tqdm(requests, desc="loglikelihood", disable=False)
        for (_, context_enc, continuation_enc) in iterator:
            results.append(self._score_tokens(context_enc, continuation_enc))
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> list[float]:
        scores: list[float] = []
        iterator = requests if disable_tqdm else tqdm(requests, desc="loglikelihood_rolling", disable=False)
        for (text,) in iterator:
            token_list = self.tok_encode(text)
            if not token_list:
                scores.append(0.0)
                continue

            logprob_total = 0.0
            windows = map(
                make_disjoint_window,
                get_rolling_token_windows(
                    token_list=token_list,
                    prefix_token=self.prefix_token_id,
                    max_seq_len=self.max_length,
                    context_len=1,
                ),
            )
            for context_enc, continuation_enc in windows:
                logprob, _ = self._score_tokens(context_enc, continuation_enc)
                logprob_total += logprob
            scores.append(logprob_total)
        return scores

    def _generate_tokens(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        idx = input_ids
        for _ in range(int(max_new_tokens)):
            idx_cond = idx if idx.size(1) <= self.max_length else idx[:, -self.max_length :]
            with torch.inference_mode():
                with self._autocast():
                    logits = self._model_logits(idx_cond)
            logits = logits[:, -1, :]
                        # Clamp to valid vocab range to prevent sampling OOV tokens
            vocab_size = self.vocab_size  # should be 50257 for gpt2
            logits = logits[:, :vocab_size]

            if temperature != 1.0:
                logits = logits / float(temperature)

            if top_k is not None:
                values, _ = torch.topk(logits, min(int(top_k), logits.size(-1)))
                logits = torch.where(logits < values[:, [-1]], torch.full_like(logits, float("-inf")), logits)

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cumulative_probs > float(top_p)
                mask[..., 0] = False
                sorted_logits = torch.where(mask, torch.full_like(sorted_logits, float("-inf")), sorted_logits)
                logits = torch.full_like(logits, float("-inf")).scatter(1, sorted_indices, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            # Guard against nan/inf from degenerate logit distributions
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
            if probs.sum() == 0:
                probs = torch.ones_like(probs)  # uniform fallback
            probs = probs / probs.sum(dim=-1, keepdim=True)  # renormalize
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx

    def _apply_until(self, generated_tokens: list[int], until: Optional[list[str]]) -> str:
        text = self.tok_decode(generated_tokens)
        if not until:
            return text
        stop_positions = [pos for u in until if (pos := text.find(u)) != -1]
        if stop_positions:
            text = text[: min(stop_positions)]
        return text

    def generate_until(self, requests, disable_tqdm: bool = False) -> list[str]:
        results: list[str] = []
        iterator = requests if disable_tqdm else tqdm(requests, desc="generate_until", disable=False)

        for request in iterator:
            context = request.args[0]
            gen_kwargs = request.args[1] if len(request.args) > 1 else {}
            kwargs = {**self._default_gen_kwargs, **(gen_kwargs or {})}

            max_gen_toks = int(kwargs.pop("max_gen_toks", self.max_gen_toks))
            until = kwargs.pop("until", None)
            until = [until] if isinstance(until, str) else until

            temperature = float(kwargs.pop("temperature", 0.5))
            top_k = kwargs.pop("top_k", None)
            top_p = kwargs.pop("top_p", None)

            context_tokens = self.tok_encode(context)
            max_ctx_len = max(1, self.max_length - max_gen_toks)
            if len(context_tokens) > max_ctx_len:
                context_tokens = context_tokens[-max_ctx_len:]

            idx = torch.tensor(context_tokens, device=self.device, dtype=torch.long).unsqueeze(0)
            generated = self._generate_tokens(
                idx,
                max_new_tokens=max_gen_toks,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            new_tokens = generated[0].tolist()[len(context_tokens) :]
            results.append(self._apply_until(new_tokens, until))
        return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate recurrentGPT checkpoints with lm-evaluation-harness.")
    p.add_argument("--checkpoint", required=True, help="Path to ckpt.pt or its containing directory.")
    p.add_argument("--tasks", required=True, help="Comma-separated list of lm-eval task names.")
    p.add_argument("--num_fewshot", type=int, default=0, help="Number of few-shot examples.")
    p.add_argument("--limit", type=int, default=None, help="Optional per-task example cap.")
    p.add_argument("--device", default=None, help="Device string, e.g., cuda or cpu.")
    p.add_argument("--dtype", default="auto", help="Model dtype: auto|float32|float16|bfloat16.")
    p.add_argument("--recurrences", type=int, default=None, help="Override recurrent steps at eval time (maps to n=...).")
    p.add_argument("--max_gen_toks", type=int, default=256, help="Max new tokens for generative tasks.")
    p.add_argument("--meta_path", type=str, default=None, help="Optional path to meta.pkl for tokenization.")
    p.add_argument("--output_path", type=str, default=None, help="Where to write the full results JSON.")
    p.add_argument("--compile", action="store_true", help="Use torch.compile for the loaded model.")
    p.add_argument("--seed", type=int, default=1337, help="Random seed for sampling.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    lm = RecurrentGPTLM(
        checkpoint_path=args.checkpoint,
        device=args.device,
        dtype=args.dtype,
        max_gen_toks=args.max_gen_toks,
        recurrences=args.recurrences,
        meta_path=args.meta_path,
        compile_model=args.compile,
    )

    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        batch_size=lm.batch_size,
        device=args.device,
        limit=args.limit,
        gen_kwargs={"max_gen_toks": args.max_gen_toks},
    )

    if args.output_path:
        out_path = Path(args.output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print(f"Wrote full results to {out_path}")

    print(json.dumps(results.get("results", results), indent=2))


if __name__ == "__main__":
    main()
