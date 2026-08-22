# GPT-2 medium dense baseline (24 layers, ~354M parameters).
# Table 1, shaded rows.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/gpt2_medium.py

exec(open("config/_common.py").read())

out_dir = "logs/gpt2-medium"
wandb_run_name = "gpt2-medium"

batch_size = 8
gradient_accumulation_steps = 60

n_layer = 24
n_head = 16
n_embd = 1024

# No recurrence: a single pass through n_layer unique blocks.
n_layers_prelude = 0
n_layers_coda = 0
prelude_injection = False
gating = False
noise_std = 0.0
recurrence_min = 1
recurrence_max = 1
