"""
Stage 2 Finetuning for GLMC + CAM on iNaturalist2018

This script loads GLMC's pretrained checkpoint and finetunes with:
1. Counterfactual class-aware channel attention (CAM)
2. Invariance loss + Modulation loss + Diversity loss
3. Top-K inference with auxiliary head
4. Logits adjustment for long-tail debiasing

Dataset: iNaturalist2018 (8142 classes)
Architecture: ResNeXt50_32x4d
"""

import argparse
import os
import random
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
from torch.utils.data.sampler import WeightedRandomSampler
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
from utils import *
from imbalance_inaturalist import iNaturalist18, get_inaturalist_transforms
from losses import LDAMLoss, FocalLoss
from models.GLMC_resnet_imagenet import resnext50_32x4d_glmc_imagenet
import math

parser = argparse.ArgumentParser(description='GLMC + CAM Stage 2 Finetuning on iNaturalist2018')
parser.add_argument('--dataset', default='inaturalist2018', type=str, help='dataset name')
parser.add_argument('--arch', default='resnext50_glmc', type=str,
                    help='model architecture')
parser.add_argument('--loss_type', default="CE", type=str, help='loss type (CE/LDAM/Focal)')
parser.add_argument('--exp_str', default='GLMC_CAM_stage2', type=str, help='experiment identifier')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 8)')
parser.add_argument('--epochs', default=30, type=int, metavar='N',
                    help='number of total epochs to run in stage 2')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=96, type=int,
                    metavar='N', help='mini-batch size (default: 64 for iNaturalist)')
parser.add_argument('--lr', '--learning-rate', default=0.005, type=float,
                    metavar='LR', help='initial learning rate for stage 2', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                    metavar='W', help='weight decay (default: 5e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=50, type=int,
                    metavar='N', help='print frequency (default: 50)')
parser.add_argument('--resume',
                    default="/home/xiejiangna/code_exercise/GLMC-main/inaturalist18-checkpoint/inat_72.21.tar",
                    type=str, metavar='PATH',
                    help='path to GLMC stage 1 checkpoint for iNaturalist2018')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_GLMC_CAM_iNaturalist')
parser.add_argument('--root_model', type=str, default='checkpoint_GLMC_CAM_iNaturalist')

# Stage 2 CAM specific arguments
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation: Use class-agnostic modulation')
parser.add_argument('--inv-weight', default=1.5, type=float,
                    help='weight for invariance loss')
parser.add_argument('--no-counterfactual', action='store_true', default=False,
                    help='Disable counterfactual reasoning (ablation)')
parser.add_argument('--topk', default=5, type=int,
                    help='Number of top-k candidates for inference (default: 5)')

# iNaturalist2018-specific arguments
parser.add_argument('--inaturalist-root', 
                    default='/home/six_Tela_Byte_Disk/dataSet/iNaturalist2018/',
                    type=str, help='iNaturalist2018 data root directory')
parser.add_argument('--inaturalist-train-txt', 
                    default='./data_txt/iNaturalist18_train.txt',
                    type=str, help='iNaturalist2018 train txt file')
parser.add_argument('--inaturalist-val-txt', 
                    default='./data_txt/iNaturalist18_val.txt',
                    type=str, help='iNaturalist2018 val txt file')
parser.add_argument('--attention-layer', default=4, type=int,
                    help='Which layer to insert attention (1, 2, 3, 4)')
parser.add_argument('--attention-blocks', default="1,2", type=str,
                    help='Which blocks in the layer to use attention (e.g., "1,2")')
parser.add_argument('--auxiliary-head-layer', default='2', type=str,
                    help='Which layer to extract features for auxiliary head (early, 1, 2, 3, 4)')
parser.add_argument('--enable-grid-search', action='store_true', default=False,
                    help='Enable tau parameter grid search (slow, use only when needed)')

best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.5

def main():
    args = parser.parse_args()
    
    # Modify store name
    method_str = 'GLMC_CAM' if not args.no_counterfactual else 'GLMC_baseline'
    if args.pure_se:
        method_str += '_pure_se'
    if args.class_agnostic:
        method_str += '_agnostic'
    
    args.store_name = '_'.join([args.dataset, args.arch, args.loss_type, 
                                method_str, args.exp_str])
    prepare_folders(args)
    
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
    
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")
    
    ngpus_per_node = torch.cuda.device_count()
    main_worker(args.gpu, ngpus_per_node, args)

def main_worker(gpu, ngpus_per_node, args):
    global best_acc1, best_tau_aux, best_tau_main
    args.gpu = gpu
    
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")
    
    # iNaturalist2018: 8142 classes
    num_classes = 8142
    print(f"=> creating model '{args.arch}' with CAM for iNaturalist2018 ({num_classes} classes)")
    
    # Get class frequency information
    print("Loading dataset to get class frequencies...")
    train_dataset_temp = iNaturalist18(
        root=args.inaturalist_root,
        txt=args.inaturalist_train_txt,
        transform=None,
        train=True
    )
    cls_num_list = train_dataset_temp.get_cls_num_list()
    print(f"Class frequency range: {min(cls_num_list)} - {max(cls_num_list)}")
    
    # Parse attention_blocks
    if args.attention_blocks is not None:
        attention_blocks = [int(x) for x in args.attention_blocks.split(',')]
    else:
        attention_blocks = None
    
    # Parse auxiliary_head_layer
    if args.auxiliary_head_layer.isdigit():
        auxiliary_head_layer = int(args.auxiliary_head_layer)
    else:
        auxiliary_head_layer = args.auxiliary_head_layer
    
    # Create model with CAM
    model = resnext50_32x4d_glmc_imagenet(
        num_classes=num_classes,
        use_class_attention=True,
        class_frequencies=cls_num_list,
        use_modulation=not args.pure_se,
        class_agnostic=args.class_agnostic,
        use_counterfactual=not args.no_counterfactual,
        use_auxiliary_head=True,
        attention_layer=args.attention_layer,
        attention_blocks=attention_blocks,
        auxiliary_head_layer=auxiliary_head_layer
    )
    
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()
    
    # Load GLMC Stage 1 checkpoint
    if args.resume and os.path.isfile(args.resume):
        print(f"=> loading GLMC checkpoint '{args.resume}'")
        checkpoint = torch.load(args.resume, map_location=f'cuda:{args.gpu}')
        
        # Handle state dict mapping
        state_dict = checkpoint['state_dict']
        new_state_dict = {}
        
        for k, v in state_dict.items():
            # Remove 'module.' prefix if exists
            if k.startswith('module.'):
                k = k[7:]
            
            # Skip GLMC-specific heads
            if 'projection_head' in k or 'contrast_head' in k:
                continue
            
            # Keep fc and fc_cb as is for iNaturalist
            new_state_dict[k] = v
        
        # Load weights (strict=False for new CAM modules)
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
        print(f"=> loaded checkpoint (epoch {checkpoint.get('epoch', 'unknown')})")
        print(f"Missing keys (expected for CAM modules): {len(missing_keys)}")
        print(f"Unexpected keys: {len(unexpected_keys)}")
    else:
        print(f"=> no checkpoint found at '{args.resume}'")
        print("=> training from scratch (not recommended)")
    
    # Unfreeze parameters for finetuning
    attention_params = []
    backbone_params = []
    auxiliary_params = []
    
    unfreeze_layer_name = f'layer{args.attention_layer}'
    
    for name, param in model.named_parameters():
        if 'auxiliary_head' in name:
            auxiliary_params.append(param)
            param.requires_grad = True
        elif 'attention' in name or 'prototype' in name or 'class_modulation' in name:
            attention_params.append(param)
            param.requires_grad = True
        elif unfreeze_layer_name in name:
            backbone_params.append(param)
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    print(f"Trainable attention parameters: {len(attention_params)}")
    print(f"Trainable backbone parameters: {len(backbone_params)}")
    print(f"Trainable auxiliary head parameters: {len(auxiliary_params)}")
    
    # Optimizers with layered learning rates
    optimizer = torch.optim.SGD([
        {'params': attention_params, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': backbone_params, 'lr': args.lr * 1.0}
    ], momentum=args.momentum, weight_decay=args.weight_decay)
    
    aux_optimizer = torch.optim.SGD(
        auxiliary_params, lr=args.lr * 0.5,
        momentum=args.momentum,
        weight_decay=args.weight_decay
    )
    
    cudnn.benchmark = True
    
    # Data loading
    print("Loading iNaturalist2018 dataset...")
    transform_train = get_inaturalist_transforms(train=True, input_size=224)
    transform_val = get_inaturalist_transforms(train=False, input_size=224)
    
    train_dataset = iNaturalist18(
        root=args.inaturalist_root,
        txt=args.inaturalist_train_txt,
        transform=transform_train,
        train=True
    )
    
    val_dataset = iNaturalist18(
        root=args.inaturalist_root,
        txt=args.inaturalist_val_txt,
        transform=transform_val,
        train=False
    )
    
    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list
    
    # Create weighted sampler for class-balanced sampling
    print("Creating weighted sampler for class-balanced sampling...")
    weights = []
    for label in train_dataset.labels:
        weights.append(1.0 / cls_num_list[label])
    
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers, pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=64, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )
    
    # Init logs
    log_training = open(os.path.join(args.root_log, args.store_name, 'log_train.csv'), 'w')
    log_testing = open(os.path.join(args.root_log, args.store_name, 'log_test.csv'), 'w')
    with open(os.path.join(args.root_log, args.store_name, 'args.txt'), 'w') as f:
        f.write(str(args))
    tf_writer = SummaryWriter(log_dir=os.path.join(args.root_log, args.store_name))
    
    # Set class weights
    beta = 0.9999
    effective_num = 1.0 - np.power(beta, cls_num_list)
    per_cls_weights = (1.0 - beta) / np.array(effective_num)
    per_cls_weights = per_cls_weights / np.sum(per_cls_weights) * len(cls_num_list)
    per_cls_weights = torch.FloatTensor(per_cls_weights).cuda(args.gpu)
    
    if args.loss_type == 'CE':
        criterion = nn.CrossEntropyLoss(weight=per_cls_weights).cuda(args.gpu)
    elif args.loss_type == 'LDAM':
        criterion = LDAMLoss(cls_num_list=cls_num_list, max_m=0.5, s=30, 
                           weight=per_cls_weights).cuda(args.gpu)
    elif args.loss_type == 'Focal':
        criterion = FocalLoss(weight=per_cls_weights, gamma=1).cuda(args.gpu)
    else:
        raise ValueError(f'Unknown loss type: {args.loss_type}')
    
    # Training loop
    for epoch in range(args.start_epoch, args.epochs):
        # Update confusion matrix every 5 epochs
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print(f"Updating confusion matrix at epoch {epoch}...")
            update_confusion_matrix(model, train_loader, args)
        
        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)
        
        # Train for one epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, 
              epoch, args, log_training, tf_writer)
        
        # Evaluate
        acc1 = validate(val_loader, model, criterion, epoch, args, 
                       log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)
        
        # Grid search for tau parameters if new best
        if acc1 > best_acc1:
            print("\n" + "="*80)
            print(f"New best accuracy: {acc1:.3f}% (previous: {best_acc1:.3f}%)")
            
            if args.enable_grid_search:
                print("Starting tau parameter grid search...")
                print("="*80 + "\n")
                
                search_acc, search_tau_aux, search_tau_main = grid_search_tau(
                    val_loader, model, criterion, epoch, args, log_testing, tf_writer
                )
                
                if search_acc > acc1:
                    print(f"\nGrid search improved: {acc1:.3f}% -> {search_acc:.3f}%")
                    best_acc1 = search_acc
                    best_tau_aux = search_tau_aux
                    best_tau_main = search_tau_main
                else:
                    best_acc1 = acc1
            else:
                print("Grid search disabled")
                print("="*80 + "\n")
                best_acc1 = acc1
        
        # Save checkpoint
        is_best = best_acc1 == max(best_acc1, acc1)
        
        tf_writer.add_scalar('acc/test_top1_best', best_acc1, epoch)
        tf_writer.add_scalar('tau/best_tau_aux', best_tau_aux, epoch)
        tf_writer.add_scalar('tau/best_tau_main', best_tau_main, epoch)
        
        output_best = f'Best Prec@1: {best_acc1:.3f} (tau_aux={best_tau_aux:.1f}, tau_main={best_tau_main:.1f})\n'
        print(output_best)
        log_testing.write(output_best + '\n')
        log_testing.flush()
        
        save_checkpoint(args, {
            'epoch': epoch + 1,
            'arch': args.arch,
            'state_dict': model.state_dict(),
            'best_acc1': best_acc1,
            'best_tau_aux': best_tau_aux,
            'best_tau_main': best_tau_main,
            'optimizer': optimizer.state_dict(),
        }, is_best)

# Import training and validation functions from GLMC_stage2.py
# (These are the same, so we reuse them)
from GLMC_stage2 import (
    train, validate, grid_search_tau, update_confusion_matrix,
    get_loss_weights, distillation_loss, adjust_learning_rate,
    adjust_learning_rate_aux
)

if __name__ == '__main__':
    main()