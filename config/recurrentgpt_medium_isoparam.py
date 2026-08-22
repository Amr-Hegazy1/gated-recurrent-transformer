# RecurrentGPT Medium, isoParam regime: 2+20x4+2.
# 24 unique blocks, 84 block executions per forward pass, ~354M parameters.
# Matched against the 24L GPT-2 medium baseline; Table 1.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/recurrentgpt_medium_isoparam.py

exec(open("config/_common.py").read())

out_dir = "logs/recurrentgpt-medium-isoparam"
wandb_run_name = "recurrentgpt-medium-isoparam"

batch_size = 8
gradient_accumulation_steps = 60

n_embd = 1024
n_head = 16

n_layers_prelude = 2
n_layer = 20
n_layers_coda = 2
recurrence_max = 4
