## Introduction
This is the implementation of the paper *Boosting Long-Tailed Visual Recognition
with Counterfactual Attention Modulation:
Combating Bias from Class Level to Sample Level*.

**TL;DR**: A plug-and-play Counterfactual Attention Modulation (CAM) framework that combats hierarchical distribution bias in long-tailed recognition via class-aware attention modulation and context-aware attention condensation.

**Abstract**:
While attention modulation aggregates context clues along spatial or channel 
dimensions, it fails to reduce the imbalanced bias for long-tailed recognition,
due to the hierarchy of distribution of tail classes and head classes. By 
regarding the bias as two types: class-level bias and sample-level bias, 
we propose a divide-and-conquer framework called Counterfactual Attention 
Modulation (CAM). CAM consists of two branches: C1AM and C2AM. The C1AM 
branch combats the class-level bias with class-aware attention modulation, 
by designing class modulators during training and dual logit adjustment 
during inference. The former actively focuses on intra-class knowledge, 
while the latter alleviates the class confusion issue when test samples
pass through C1AM. The C2AM branch combats the sample-level bias with 
context-aware attention condensation, by generating counterfactual samples
and an alternative attention response that serve as a causal contrast to 
the C1AM branch. By uniting C1AM and C2AM together with a gradient detachment
strategy, CAM acts as a plug-and-play module with a unified perspective on 
suppressing hierarchical distribution bias. Experiments on four long-tailed 
datasets demonstrate that, intergrating CAM with several baselines demonstrates
that CAM achieves satisfactory performance increment with small computational
overhead. 

## Dependencies and Environment Configuration
The code is built and tested on **Python 3.9** and **PyTorch 2.6.0 (CUDA 11.8)**. 

### 1. Create a Conda Environment
We strongly recommend creating a fresh conda environment to avoid package conflicts:
```bash
conda create -n cam python=3.9
conda activate cam
```
### 2. Install PyTorch Ecosystem
```bash
Install PyTorch 2.6.0 and Torchvision 0.21.0 compiled with CUDA 11.8:
pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
```
### 3. Install Required Packages
```bash
pip install numpy==1.26.4
pip install scikit-learn==1.6.1
pip install tensorboardX==2.6.4
pip install thop==0.1.1-2209072238
pip install Pillow==11.3.0
pip install pandas==2.3.3
pip install matplotlib==3.9.4
pip install scipy==1.13.1
pip install timm==1.0.27
```

## Original Code & Pretrained Checkpoints
Since CAM is a plug-and-play module designed as a multi-stage finetuning strategy, it builds upon the Stage-1 training of several excellent long-tailed recognition baselines.
Please download the original code and the necessary pretrained checkpoints (--resume) from their respective repositories:

LDAM-DRW: [https://github.com/kaidic/LDAM-DRW] 

GLMC: [https://github.com/ynu-yangpeng/GLMC] 

MISLAS: [https://github.com/JIA-Lab-research/MiSLAS] 

FCC+REMIX: [https://github.com/lijian16/FCC] 

Note: Please place the downloaded `.pth` or `.tar` checkpoint files in your designated local directory and update the `--resume` argument in the commands below accordingly.
## 💻 Training Examples
CAM can be easily integrated into different baseline methods. Below are the execution commands for Stage-2 (or Stage-3) finetuning equipped with our CAM module.
##### 1. LDAM_DRW+CAM
##### CIFAR-10-LT
```
python LDAM_DRW_cifar_stage2.py --dataset cifar10 --imb_factor 0.01 --resume [PATH_TO_LDAM_CIFAR10_CKPT]
```
##### CIFAR-100-LT
```
python LDAM_DRW_cifar_stage2.py --dataset cifar100 --imb_factor 0.01 --resume [PATH_TO_LDAM_STAGE1_CKPT]
```
#### ImageNet-LT
```
python LDAM_DRW_imagenet_stage2.py --dataset imagenet --resume [PATH_TO_LDAM_IMAGENET_CKPT]
```
#### iNaturalist 2018
```
python LDAM_DRW_inat_stage2.py --dataset inaturalist --resume [PATH_TO_LDAM_INAT_CKPT]
```

##### 2. GLMC+ CAM
##### CIFAR-10-LT
```
python GLMC_stage2_cifar.py --dataset cifar10 --arch resnet32_glmc --imb_factor 0.01 --resume [PATH_TO_GLMC_CIFAR10_CKPT]
```
##### CIFAR-100-LT
```
python GLMC_stage2_cifar.py --dataset cifar100 --arch resnet32_glmc --imb_factor 0.01 --resume [PATH_TO_GLMC_CIFAR100_CKPT]
```
##### ImageNet-LT
```
python GLMC_stage2.py --dataset imagenet --arch resnet50_glmc --resume [PATH_TO_GLMC_IMAGENET_CKPT]
```
##### iNaturalist 2018
```
python GLMC_iNaturalist_stage2.py --dataset inaturalist2018 --arch resnext50_glmc --resume [PATH_TO_GLMC_INAT_CKPT]
```
## Ablation Studies
To run the baseline without the counterfactual reasoning branch (C2AM), append the `--no-counterfactual` flag.

To test pure SE-Net without class modulation (C1AM), use `--pure-se`.

To test using a shared class-agnostic vector instead of class-specific modulation, use `--class-agnostic`.
## Parameters

| Parameter        |           Description                       | 
|------------------|---------------------------------------------|
| --dataset        |  Dataset to use (cifar10, cifar100, imagenet, inaturalist, inaturalist2018)                           |
| --arch           |   Network architecture (resnet32, resnet50, resnext50_glmc, fcc_resnet32 etc.)                            |
| --resume         |   Path to the baseline's pretrained checkpoint for initialization                     |
| --imb_factor     |  Imbalance factor for CIFAR datasets (e.g., 0.01 for IF 100)                     |
| --topk           |   Number of top-k candidates for dual logit adjustment inference (default: 10 or 5)                      |
| --inv-weight     |Weight for the invariance loss in the C2AM branch                    |
| --distill-weight |   Weight for the auxiliary head knowledge distillation loss                             |
| --gpu            |   GPU device ID to use                   |
| --epochs         |  Number of epochs to run for the finetuning stage                                |

## 
