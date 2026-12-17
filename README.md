# MS-SATR: Multi-Stage Semantic Anchoring and
Transductive Refinement for Few-Shot Image
Classification

**Stage-Aware Semantic Prototype Fusion and Transductive Refinement for Few-Shot Image Classification**

Saman Khajeamiri, Amirreza Fateh, and Mohammad Reza Mohammadi

## Overview

MS-SATR combines features from four stages of a frozen ResNet-12 with
stage-specific class descriptions encoded by CLIP. At each stage, it refines
the class prototypes using unlabeled queries. Learned nonnegative weights
combine the four stage scores for classification.

![Overview of the MS-SATR architecture](assets/framework-overview.png)

## MiniImageNet evaluation

This repository provides the matched 5-way 1-shot and 5-shot MiniImageNet
evaluation for MS-SATR and its component baselines.

Use Python 3.10 with CUDA-enabled PyTorch 2.6.0 and torchvision 0.21.0.
Install the remaining dependencies:

```bash
python -m pip install pandas pillow numpy transformers==4.57.6
```

1. Place `train.csv`, `val.csv`, `test.csv`, and the `images/` folder together
   under `data/miniimagenet/`, or in a subfolder such as
   `data/miniimagenet/mini-imagenet-sxc/`.
2. Download `ResNet-MiniImageNet.pth` from
   [SemFew](https://github.com/zhangdoudou123/SemFew) and put it in `weights/`.
3. Keep the included prompt cache at
   `results/01_miniimagenet_ablation/llm_stage_prompts.json`.
   The evaluation uses this cache and requires no OpenAI API key.

From the repository root, check the dataset, checkpoint, and GPU, then run
the evaluation:

```bash
python experiment_01_miniimagenet_ablation.py --check
python -u experiment_01_miniimagenet_ablation.py
```

The runner saves evaluation summaries and paired comparisons under
`results/01_miniimagenet_ablation/`.
