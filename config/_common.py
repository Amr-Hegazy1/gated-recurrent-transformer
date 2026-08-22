# Training recipe shared by every configuration in the paper.
# Individual configs `exec` this file first, then override what differs.

dataset = "cccc_filtered"
block_size = 1024

# ~491,520 tokens per optimizer step for every run; batch_size and
# gradient_accumulation_steps are set per config to hit that number.
max_iters = 20000
lr_decay_iters = 20000
warmup_iters = 2000
learning_rate = 6e-4
min_lr = 6e-5
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

eval_interval = 2000
eval_iters = 200
log_interval = 10

dropout = 0.0
bias = False
seed = 1337
compile = False

wandb_log = False
wandb_project = "recurrentgpt"

# RecurrentGPT defaults
prelude_injection = True
gating = True
gate_temperature = 1.0
gate_init_bias = 4.0
noise_std = 0.1
noise_first_step_only = False
depth_sampling = "uniform"
recurrence_min = 2
