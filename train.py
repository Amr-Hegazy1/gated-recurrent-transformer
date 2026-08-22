"""
Train RecurrentGPT.

Values below are defaults. A config file under config/ overrides them, and
command-line flags of the form --key=value override the config file:

    torchrun --standalone --nproc_per_node=2 train.py \
        config/recurrentgpt_medium_isoflop.py --out_dir=logs/medium-isoflop
"""

from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import destroy_process_group, init_process_group

from model import GPT, GPTConfig
from utils import log_code_status, log_command, log_config, log_wandb_run_id

# -----------------------------------------------------------------------------
# I/O
out_dir = "out"
eval_interval = 2000
log_interval = 10
eval_iters = 200
eval_only = False
always_save_checkpoint = True
init_from = "scratch"  # "scratch" | "resume"

# logging
wandb_log = False
wandb_project = "recurrentgpt"
wandb_run_name = "recurrentgpt"
wandb_run_id = ""
wandb_resume = ""
wandb_init_timeout = 120.0

# data
dataset = "cccc_filtered"
gradient_accumulation_steps = 60  # total across ranks; divided by world size
batch_size = 8
block_size = 1024

# model sizes
n_layer = 1  # blocks inside the shared recurrent core
n_head = 12
n_embd = 768
dropout = 0.0
bias = False

# architecture
n_layers_prelude = 1
n_layers_coda = 1
prelude_injection = True
gating = True
gate_temperature = 1.0
gate_init_bias = 4.0
noise_std = 0.1
noise_first_step_only = False

# recurrence depth sampling during training
#   "uniform"   -> r ~ Uniform{recurrence_min, ..., recurrence_max}  (paper)
#   "lognormal" -> heavy-tail sampler used for the Huginn-style baseline
depth_sampling = "uniform"
recurrence_min = 2
recurrence_max = 10
recurrence_peak = 0  # lognormal mode; 0 falls back to recurrence_max

# optimization
learning_rate = 6e-4
max_iters = 20000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

# lr decay
decay_lr = True
warmup_iters = 2000
lr_decay_iters = 20000
min_lr = 6e-5

# system
seed = 1337
backend = "nccl"
device = "cuda"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
compile = True

# -----------------------------------------------------------------------------
exec(open("configurator.py").read())


def _sample_recurrences() -> int:
    """Draw the recurrence depth for one training step."""
    lo = max(1, int(recurrence_min))
    hi = max(lo, int(recurrence_max))
    if lo == hi:
        return lo
    if depth_sampling == "uniform":
        return int(np.random.randint(lo, hi + 1))
    if depth_sampling == "lognormal":
        peak = int(recurrence_peak) if int(recurrence_peak) > 0 else hi
        sigma = 0.435
        mu = math.log(max(1, peak)) + sigma**2
        return int(np.clip(round(np.random.lognormal(mu, sigma)), lo, hi))
    raise ValueError(f"unknown depth_sampling: {depth_sampling}")


def _get_lr(it: int) -> float:
    if not decay_lr:
        return learning_rate
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it >= lr_decay_iters:
        return min_lr
    if warmup_iters == lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def main() -> None:
    global gradient_accumulation_steps
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        init_process_group(backend=backend)
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device_str = f"cuda:{ddp_local_rank}"
        torch.cuda.set_device(device_str)
        master_process = ddp_rank == 0
        seed_offset = ddp_rank
        assert gradient_accumulation_steps % ddp_world_size == 0
        gradient_accumulation_steps //= ddp_world_size
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        device_str = device
        master_process = True
        seed_offset = 0

    torch.manual_seed(seed + seed_offset)
    np.random.seed(seed + seed_offset)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device_type = "cuda" if "cuda" in device_str else "cpu"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

    # data loader (memmap)
    data_dir = os.path.join("data", dataset)
    train_data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")
    val_data = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint16, mode="r")

    meta_path = os.path.join(data_dir, "meta.pkl")
    vocab_size = None
    if os.path.exists(meta_path):
        import pickle

        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        vocab_size = meta.get("vocab_size", None)
    if vocab_size is None:
        vocab_size = 50304  # GPT-2 vocab padded to a multiple of 64

    def get_batch(split: str):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix])
        if device_type == "cuda":
            x = x.pin_memory().to(device_str, non_blocking=True)
            y = y.pin_memory().to(device_str, non_blocking=True)
        else:
            x = x.to(device_str)
            y = y.to(device_str)
        return x, y

    # model
    model_args = dict(
        block_size=block_size,
        vocab_size=vocab_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        n_layers_prelude=n_layers_prelude,
        n_layers_coda=n_layers_coda,
        prelude_injection=prelude_injection,
        gating=gating,
        gate_temperature=gate_temperature,
        gate_init_bias=gate_init_bias,
        noise_std=noise_std,
        noise_first_step_only=noise_first_step_only,
        dropout=dropout,
        bias=bias,
    )

    if init_from == "resume":
        ckpt_path = os.path.join(out_dir, "ckpt.pt")
        checkpoint = torch.load(ckpt_path, map_location=device_str)
        model_args.update(checkpoint.get("model_args", {}))
        model = GPT(GPTConfig.from_checkpoint_args(model_args))
        state_dict = checkpoint["model"]
        unwanted_prefix = "_orig_mod."
        for k, v in list(state_dict.items()):
            if k.startswith(unwanted_prefix):
                state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
        model.load_state_dict(state_dict, strict=True)
        iter_num = int(checkpoint.get("iter_num", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", 1e9))
    else:
        model = GPT(GPTConfig(**model_args))
        iter_num = 0
        best_val_loss = 1e9

    model.to(device_str)

    num_params = model.get_num_params(non_embedding=True)
    tokens_per_step = batch_size * block_size * gradient_accumulation_steps * ddp_world_size
    if master_process:
        print(f"Model has {num_params:,} parameters (non-embedding)")
        print(f"Tokens per optimizer step: {tokens_per_step:,}")
        expected_total_ttp = max_iters * tokens_per_step / num_params if num_params > 0 else 0
        print(f"Expected tokens per parameter at max_iters={max_iters}: {expected_total_ttp:.2f}")

        os.makedirs(out_dir, exist_ok=True)
        log_config({**model_args, "dataset": dataset}, out_dir)
        log_command(out_dir)
        log_code_status(out_dir)

    optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == "float16"))

    if init_from == "resume":
        optimizer.load_state_dict(checkpoint["optimizer"])

    if compile:
        model = torch.compile(model)

    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank], find_unused_parameters=True)

    raw_model = model.module if ddp else model

    @torch.no_grad()
    def estimate_loss():
        out = {}
        model.eval()
        for split in ["train", "val"]:
            losses = torch.zeros(eval_iters, device=device_str)
            for k in range(eval_iters):
                X, Y = get_batch(split)
                with ctx:
                    _, loss = model(X, Y, n=_sample_recurrences())
                losses[k] = loss
            out[split] = losses.mean().item()
        model.train()
        return out

    if wandb_log and master_process:
        import wandb

        init_kwargs = {"project": wandb_project, "name": wandb_run_name}
        run_id = str(wandb_run_id).strip()
        resume_mode = str(wandb_resume).strip()
        if run_id:
            init_kwargs["id"] = run_id
            init_kwargs["resume"] = resume_mode if resume_mode else "allow"
        else:
            init_kwargs["config"] = {**model_args, "num_params": num_params}
        init_kwargs["settings"] = wandb.Settings(init_timeout=float(wandb_init_timeout))
        try:
            wandb.init(**init_kwargs)
            log_wandb_run_id(out_dir, wandb.run.id)
        except Exception as err:
            print(f"wandb.init failed ({err}); disabling wandb logging.")
            globals()["wandb_log"] = False

    X, Y = get_batch("train")
    t0 = time.time()
    running_mfu = -1.0
    n = recurrence_max

    while True:
        lr = _get_lr(iter_num)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_num % eval_interval == 0 and master_process:
            losses = estimate_loss()
            print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            if wandb_log:
                wandb.log(
                    {
                        "iter": iter_num,
                        "train/loss": losses["train"],
                        "val/loss": losses["val"],
                        "lr": lr,
                        "tokens_per_param": iter_num * tokens_per_step / num_params if num_params > 0 else 0,
                    }
                )

            if losses["val"] < best_val_loss or always_save_checkpoint:
                best_val_loss = min(best_val_loss, losses["val"])
                if iter_num > 0:
                    checkpoint = {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                    }
                    torch.save(checkpoint, os.path.join(out_dir, "ckpt.pt"))

        if iter_num == 0 and eval_only:
            break

        # forward/backward/update
        for micro_step in range(gradient_accumulation_steps):
            if ddp:
                model.require_backward_grad_sync = micro_step == gradient_accumulation_steps - 1
            n = _sample_recurrences()
            with ctx:
                _, loss = model(X, Y, n=n)
                loss = loss / gradient_accumulation_steps
            X, Y = get_batch("train")
            scaler.scale(loss).backward()

        if grad_clip != 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        iter_num += 1

        if iter_num % log_interval == 0 and master_process:
            mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt, n_recurrences=n)
            running_mfu = mfu if running_mfu < 0 else 0.9 * running_mfu + 0.1 * mfu
            if wandb_log:
                wandb.log({"iter": iter_num, "train/mfu": running_mfu * 100.0})

        if iter_num > max_iters:
            break

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
