# GPT-2 small dense baseline (12 layers, ~124M parameters).
# Table 1, shaded rows.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/gpt2_small.py

exec(open("config/_common.py").read())

out_dir = "logs/gpt2-small"
wandb_run_name = "gpt2-small"

batch_size = 8
gradient_accumulation_steps = 60

n_layer = 12
n_head = 12
n_embd = 768

# No recurrence: a single pass through n_layer unique blocks.
n_layers_prelude = 0
n_layers_coda = 0
prelude_injection = False
gating = False
noise_std = 0.0
recurrence_min = 1
recurrence_max = 1
