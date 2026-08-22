
## cccc_filtered dataset

after running `prepare.py` (preprocess) we get `train.bin` and `val.bin`,
tokenized with the GPT-2 BPE, split from the single `train` split via a
0.05% held-out val set.

this comes from ~6.85M documents in total (~58GB of UTF-8 text).

references:

- [common-pile/cccc_filtered](https://huggingface.co/datasets/common-pile/cccc_filtered) dataset card
