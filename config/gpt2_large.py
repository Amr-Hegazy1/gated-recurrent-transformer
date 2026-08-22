# GPT-2 large dense baseline (36 layers, ~774M parameters).
# Table 1, shaded rows.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/gpt2_large.py

exec(open("config/_common.py").read())

out_dir = "logs/gpt2-large"
wandb_run_name = "gpt2-large"

batch_size = 5
gradient_accumulation_steps = 96

n_layer = 36
n_head = 20
n_embd = 1280

# No recurrence: a single pass through n_layer unique blocks.
n_layers_prelude = 0
n_layers_coda = 0
prelude_injection = False
gating = False
noise_std = 0.0
recurrence_min = 1
recurrence_max = 1
