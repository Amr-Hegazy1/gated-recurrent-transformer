# RecurrentGPT Large, isoParam regime: 3+30x6+3.
# 36 unique blocks, 186 block executions per forward pass, ~774M parameters.
# Matched against the 36L GPT-2 large baseline; Table 1.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/recurrentgpt_large_isoparam.py

exec(open("config/_common.py").read())

out_dir = "logs/recurrentgpt-large-isoparam"
wandb_run_name = "recurrentgpt-large-isoparam"

batch_size = 5
gradient_accumulation_steps = 96

n_embd = 1280
n_head = 20

n_layers_prelude = 3
n_layer = 30
n_layers_coda = 3
recurrence_max = 6
