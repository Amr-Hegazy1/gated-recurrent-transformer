# RecurrentGPT Medium, isoFLOP regime: 2+5x4+2.
# 9 unique blocks, 24 block executions per forward pass, ~124M parameters.
# Matched against the 24L GPT-2 medium baseline; Table 1.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/recurrentgpt_medium_isoflop.py

exec(open("config/_common.py").read())

out_dir = "logs/recurrentgpt-medium-isoflop"
wandb_run_name = "recurrentgpt-medium-isoflop"

batch_size = 8
gradient_accumulation_steps = 60

n_embd = 1024
n_head = 16

n_layers_prelude = 2
n_layer = 5
n_layers_coda = 2
recurrence_max = 4
