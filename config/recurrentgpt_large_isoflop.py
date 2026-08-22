# RecurrentGPT Large, isoFLOP regime: 1+5x6+5.
# 11 unique blocks, 36 block executions per forward pass, ~288M parameters.
# Matched against the 36L GPT-2 large baseline; Table 1.
#
#   torchrun --standalone --nproc_per_node=2 train.py config/recurrentgpt_large_isoflop.py

exec(open("config/_common.py").read())

out_dir = "logs/recurrentgpt-large-isoflop"
wandb_run_name = "recurrentgpt-large-isoflop"

batch_size = 5
gradient_accumulation_steps = 96

n_embd = 1280
n_head = 20

n_layers_prelude = 1
n_layer = 5
n_layers_coda = 5
recurrence_max = 6
