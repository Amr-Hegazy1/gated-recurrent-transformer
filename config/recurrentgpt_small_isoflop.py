# RecurrentGPT Small, isoFLOP regime: 1+1x10+1.
# 3 unique blocks, 12 block executions per forward pass, ~36M parameters.
# Matched against the 12L GPT-2 small baseline; Table 1.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/recurrentgpt_small_isoflop.py

exec(open("config/_common.py").read())

out_dir = "logs/recurrentgpt-small-isoflop"
wandb_run_name = "recurrentgpt-small-isoflop"

batch_size = 8
gradient_accumulation_steps = 60

n_embd = 768
n_head = 12

n_layers_prelude = 1
n_layer = 1
n_layers_coda = 1
recurrence_max = 10
