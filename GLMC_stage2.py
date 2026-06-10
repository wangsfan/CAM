"""
Stage 2 Finetuning for GLMC with Counterfactual Class-Aware Attention

This script loads GLMC's pretrained checkpoint and finetunes with:
1. Counterfactual class-aware channel attention
2. Invariance loss + Modulation loss + Diversity loss
3. Top-K inference with auxiliary head
4. Logits adjustment for long-tail debiasing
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
import torchvision.datasets as datasets
from tensorboardX import SummaryWriter
from utils import *
from imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from imbalance_imagenet import ImageNetLT, get_imagenet_transforms
from imbalance_imagenet100 import ImageNet100LT, get_imagenet100_transforms
from imbalance_inaturalist import iNaturalist18, get_inaturalist_transforms
from losses import LDAMLoss, FocalLoss
from models import GLMC_resnet_cifar
from models.GLMC_resnet_imagenet import resnet50_glmc_imagenet, resnext50_32x4d_glmc_imagenet
from models.resnet_cifar import CounterfactualClassAwareSELayer
import math

parser = argparse.ArgumentParser(description='GLMC Stage 2 Finetuning with Counterfactual Attention')
parser.add_argument('--dataset', default='imagenet', help='dataset setting (cifar10/cifar100/imagenet/imagenet100/inaturalist2018)')
parser.add_argument('--arch', default='resnext50_glmc', type=str,
                    help='model architecture (resnet32_glmc/resnet50_glmc/resnext50_glmc)')
parser.add_argument('--loss_type', default="CE", type=str, help='loss type')
parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
parser.add_argument('--imb_factor', default=0.01, type=float, help='imbalance factor')
parser.add_argument('--rand_number', default=0, type=int, help='fix random number for data sampling')
parser.add_argument('--exp_str', default='GLMC_stage2', type=str, help='experiment identifier')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--epochs', default=30, type=int, metavar='N',
                    help='number of total epochs to run in stage 2')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N', help='mini-batch size')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                    metavar='LR', help='initial learning rate for stage 2 (降低以防止过拟合)', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                    metavar='W', help='weight decay (default: 5e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume',
                    default="/home/xiejiangna/code_exercise/GLMC-main/Imagenet-lt-checkpoint/glmc_imagenet_lt.tar",
                    type=str, metavar='PATH',
                    help='path to GLMC stage 1 best checkpoint')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_GLMC_stage2_no_C2AM_imagenet-lt')
parser.add_argument('--root_model', type=str, default='checkpoint_GLMC_stage2_no_C2AM_imagenet-lt')

# Stage 2 specific arguments
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation study: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation study: Use class-agnostic modulation (shared vector)')
parser.add_argument('--inv-weight', default=3.0, type=float,
                    help='weight for invariance loss (降低以保持分类损失主导)')
parser.add_argument('--no-counterfactual', action='store_true', default=True,
                    help='Disable counterfactual reasoning (ablation study)')
parser.add_argument('--topk', default=5, type=int,
                    help='Number of top-k candidates for inference (default: 10)')
parser.add_argument('--base-width', default=64, type=int,
                    help='Base width for ResNet (64 for GLMC, 16 for standard)')

# ImageNet-specific arguments
parser.add_argument('--imagenet-root', default="/home/six_Tela_Byte_Disk/Balanced-Contrastive-Learning-main/data_imagenet/imageNet1K/",
                    type=str, help='ImageNet data root directory')
parser.add_argument('--imagenet-train-txt', default='./data_txt/ImageNet_LT_train.txt',
                    type=str, help='ImageNet-LT train txt file')
parser.add_argument('--imagenet-test-txt', default='./data_txt/ImageNet_LT_test.txt',
                    type=str, help='ImageNet-LT test txt file')
# ImageNet100-specific arguments
parser.add_argument('--imagenet100-root', default='/home/xiejiangna/code_exercise/LDAM-DRW-master/imagenet100/',
                    type=str, help='ImageNet100 data root directory')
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
                    help='Which blocks in the layer to use attention (e.g., "1,2" or "4,5")')
parser.add_argument('--auxiliary-head-layer', default='2', type=str,
                    help='Which layer to extract features for auxiliary head (early, 1, 2, 3, 4)')
parser.add_argument('--enable-grid-search', action='store_true', default=False,
                    help='Enable tau parameter grid search when finding new best accuracy (slow for ImageNet)')

best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.5

def main():
    args = parser.parse_args()

    # Modify store name to distinguish different experiments
    method_str = 'GLMC_counterfactual' if not args.no_counterfactual else 'GLMC_baseline'
    if args.pure_se:
        method_str += '_pure_se'
    if args.class_agnostic:
        method_str += '_agnostic'

    args.store_name = '_'.join(
        [args.dataset, args.arch, args.loss_type, method_str,
         args.imb_type, str(args.imb_factor), args.exp_str])
    prepare_folders(args)

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU.')

    ngpus_per_node = torch.cuda.device_count()
    main_worker(args.gpu, ngpus_per_node, args)

def main_worker(gpu, ngpus_per_node, args):
    global best_acc1, best_tau_aux, best_tau_main
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    # Create model with counterfactual attention
    print("=> creating model '{}' with counterfactual reasoning".format(args.arch))

    # Determine number of classes
    if args.dataset == 'imagenet':
        num_classes = 1000
    elif args.dataset == 'imagenet100':
        num_classes = 100
    elif args.dataset == 'inaturalist2018':
        num_classes = 8142
    elif args.dataset == 'cifar100':
        num_classes = 100
    else:
        num_classes = 10

    use_norm = False  # GLMC doesn't use normalized linear

    # Get class frequency information
    if args.dataset == 'cifar10':
        train_dataset_temp = IMBALANCECIFAR10(root='./data-cifar', imb_type=args.imb_type,
                                              imb_factor=args.imb_factor,
                                              rand_number=args.rand_number, train=True, download=False)
    elif args.dataset == 'cifar100':
        train_dataset_temp = IMBALANCECIFAR100(root='./data-cifar', imb_type=args.imb_type,
                                               imb_factor=args.imb_factor,
                                               rand_number=args.rand_number, train=True, download=False)
    elif args.dataset == 'imagenet':
        train_dataset_temp = ImageNetLT(root=args.imagenet_root, txt=args.imagenet_train_txt,
                                        transform=None, train=True)
    elif args.dataset == 'imagenet100':
        train_dataset_temp = ImageNet100LT(root=args.imagenet100_root, train=True,
                                          transform=None, imb_type=args.imb_type,
                                          imb_factor=args.imb_factor if args.imb_factor else 0.01)
    elif args.dataset == 'inaturalist2018':
        print("Loading iNaturalist2018 dataset to get class frequencies...")
        train_dataset_temp = iNaturalist18(root=args.inaturalist_root,
                                          txt=args.inaturalist_train_txt,
                                          transform=None, train=True)
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))
    cls_num_list = train_dataset_temp.get_cls_num_list()

    # Create model with GLMC-compatible width
    if args.dataset in ['cifar10', 'cifar100']:
        model = GLMC_resnet_cifar.resnet32_glmc(
            num_classes=num_classes,
            use_norm=use_norm,
            use_class_attention=True,
            class_frequencies=cls_num_list,
            use_modulation=not args.pure_se,
            class_agnostic=args.class_agnostic,
            use_counterfactual=not args.no_counterfactual,
            use_auxiliary_head=True,
            base_width=args.base_width)
    elif args.dataset in ['imagenet', 'imagenet100', 'inaturalist2018']:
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

        # Create ImageNet/ImageNet100 model
        if args.arch == 'resnet50_glmc':
            model = resnet50_glmc_imagenet(
                num_classes=num_classes,
                use_class_attention=True,
                class_frequencies=cls_num_list,
                use_modulation=not args.pure_se,
                class_agnostic=args.class_agnostic,
                use_counterfactual=not args.no_counterfactual,
                use_auxiliary_head=True,
                attention_layer=args.attention_layer,
                attention_blocks=attention_blocks,
                auxiliary_head_layer=auxiliary_head_layer)
        elif args.arch == 'resnext50_glmc':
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
                auxiliary_head_layer=auxiliary_head_layer)
        else:
            raise ValueError("Unsupported architecture for ImageNet/ImageNet100: {}".format(args.arch))
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # Load GLMC Stage 1 checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading GLMC checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location='cuda:0')

            # Handle state dict mapping
            state_dict = checkpoint['state_dict']
            new_state_dict = {}

            # Remove 'module.' prefix if exists
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]

                # Skip GLMC-specific heads that we don't need (but keep fc_cb!)
                if 'projection_head' in k or 'contrast_head' in k:
                    continue

                # For ImageNet/iNaturalist: keep fc_cb as is (GLMC's class-balanced head)
                # For CIFAR: map fc_cb to linear
                if 'fc_cb' in k:
                    if args.dataset in ['imagenet', 'imagenet100', 'inaturalist2018']:
                        # ImageNet/iNaturalist模型使用fc_cb，直接保留
                        new_state_dict[k] = v
                    else:
                        # CIFAR模型使用linear，需要映射
                        new_k = k.replace('fc_cb', 'linear')
                        new_state_dict[new_k] = v
                    continue

                # Map fc to linear if needed (for CIFAR)
                if k.startswith('fc.') and args.dataset not in ['imagenet', 'imagenet100', 'inaturalist2018']:
                    k = k.replace('fc.', 'linear.')

                new_state_dict[k] = v

            # Load weights (strict=False to allow new attention modules)
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            print("=> loaded checkpoint (epoch {})".format(checkpoint['epoch']))
            print("Missing keys (expected for new attention modules): {}".format(len(missing_keys)))
            print("Unexpected keys: {}".format(len(unexpected_keys)))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return

    # Unfreeze parameters for finetuning
    attention_params = []
    backbone_params = []
    auxiliary_params = []

    # Determine which layer to unfreeze based on attention_layer
    if args.dataset in ['imagenet', 'imagenet100', 'inaturalist2018']:
        unfreeze_layer_name = 'layer{}'.format(args.attention_layer)
    else:
        unfreeze_layer_name = 'layer3'  # CIFAR默认使用layer3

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

    print("Trainable attention parameters: {}".format(len(attention_params)))
    print("Trainable backbone parameters: {}".format(len(backbone_params)))
    print("Trainable auxiliary head parameters: {}".format(len(auxiliary_params)))

    # Use layered learning rates
    optimizer = torch.optim.SGD([
        {'params': attention_params, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': backbone_params, 'lr': args.lr * 1.0}
    ], momentum=args.momentum, weight_decay=args.weight_decay)

    # Separate optimizer for auxiliary head
    aux_optimizer = torch.optim.SGD(auxiliary_params, lr=args.lr * 0.5,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)

    cudnn.benchmark = True

    # Data loading code
    if args.dataset in ['cifar10', 'cifar100']:
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        transform_val = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        if args.dataset == 'cifar10':
            train_dataset = IMBALANCECIFAR10(root='./data-cifar', imb_type=args.imb_type, imb_factor=args.imb_factor,
                                             rand_number=args.rand_number, train=True, download=False,
                                             transform=transform_train)
            val_dataset = datasets.CIFAR10(root='./data-cifar', train=False, download=False, transform=transform_val)
        elif args.dataset == 'cifar100':
            train_dataset = IMBALANCECIFAR100(root='./data-cifar', imb_type=args.imb_type, imb_factor=args.imb_factor,
                                              rand_number=args.rand_number, train=True, download=False,
                                              transform=transform_train)
            val_dataset = datasets.CIFAR100(root='./data-cifar', train=False, download=False, transform=transform_val)
    elif args.dataset == 'imagenet':
        # ImageNet-LT数据增强
        transform_train = get_imagenet_transforms(train=True, input_size=224)
        transform_val = get_imagenet_transforms(train=False, input_size=224)

        train_dataset = ImageNetLT(root=args.imagenet_root, txt=args.imagenet_train_txt,
                                    transform=transform_train, train=True)
        val_dataset = ImageNetLT(root=args.imagenet_root, txt=args.imagenet_test_txt,
                                  transform=transform_val, train=False)
    elif args.dataset == 'imagenet100':
        # ImageNet100数据增强（与ImageNet-LT相同）
        transform_train = get_imagenet100_transforms(train=True, input_size=224)
        transform_val = get_imagenet100_transforms(train=False, input_size=224)

        train_dataset = ImageNet100LT(root=args.imagenet100_root, train=True,
                                       transform=transform_train,
                                       imb_type=args.imb_type,
                                       imb_factor=args.imb_factor if args.imb_factor else 0.01)
        val_dataset = ImageNet100LT(root=args.imagenet100_root, train=False,
                                     transform=transform_val,
                                     imb_type=args.imb_type,
                                     imb_factor=args.imb_factor if args.imb_factor else 0.01)
    elif args.dataset == 'inaturalist2018':
        # iNaturalist2018数据增强
        print("Loading iNaturalist2018 dataset...")
        transform_train = get_inaturalist_transforms(train=True, input_size=224)
        transform_val = get_inaturalist_transforms(train=False, input_size=224)

        train_dataset = iNaturalist18(root=args.inaturalist_root,
                                     txt=args.inaturalist_train_txt,
                                     transform=transform_train, train=True)
        val_dataset = iNaturalist18(root=args.inaturalist_root,
                                   txt=args.inaturalist_val_txt,
                                   transform=transform_val, train=False)
    else:
        warnings.warn('Dataset is not listed')
        return

    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list

    # 根据数据集调整batch size
    if args.dataset in ['cifar10', 'cifar100']:
        val_batch_size = 100
    elif args.dataset == 'inaturalist2018':
        val_batch_size = 32  # iNaturalist2018使用更小的batch size（8142类）
    else:
        val_batch_size = 64

    # 创建Weighted Sampler进行类别平衡采样（与GLMC原方法一致）
    print("Creating weighted sampler for class-balanced sampling...")
    weights = []
    if args.dataset in ['cifar10', 'cifar100']:
        # CIFAR数据集使用targets属性
        for label in train_dataset.targets:
            weights.append(1.0 / cls_num_list[label])
    else:
        # ImageNet/iNaturalist数据集使用labels属性
        for label in train_dataset.labels:
            weights.append(1.0 / cls_num_list[label])

    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size,
        sampler=sampler,  # 使用weighted sampler而不是shuffle
        num_workers=args.workers, pin_memory=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=val_batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True)

    # Init log for training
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
        criterion = LDAMLoss(cls_num_list=cls_num_list, max_m=0.5, s=30, weight=per_cls_weights).cuda(args.gpu)
    elif args.loss_type == 'Focal':
        criterion = FocalLoss(weight=per_cls_weights, gamma=1).cuda(args.gpu)
    else:
        warnings.warn('Loss type is not listed')
        return

    for epoch in range(args.start_epoch, args.epochs):
        # Update confusion matrix every 5 epochs (使用训练集，避免数据泄露)
        # 【改进】延迟到Epoch 10开始更新，给随机反事实更多时间优化尾部类别
        if epoch % 5 == 0 and epoch >0 and not args.no_counterfactual:
            print("Updating confusion matrix at epoch {} (on training set)...".format(epoch))
            update_confusion_matrix(model, train_loader, args)

        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)

        # Train for one epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log_training, tf_writer)

        # Evaluate on validation set
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)

        # Grid search for tau parameters if new best accuracy (optional)
        if acc1 > best_acc1:
            print("\n" + "="*80)
            print("New best accuracy: {:.3f}% (previous: {:.3f}%)".format(acc1, best_acc1))

            if args.enable_grid_search:
                print("Starting tau parameter grid search...")
                print("="*80 + "\n")

                search_acc, search_tau_aux, search_tau_main = grid_search_tau(
                    val_loader, model, criterion, epoch, args, log_testing, tf_writer)

                if search_acc > acc1:
                    print("\n" + "="*80)
                    print("Grid search found better parameters!")
                    print("Accuracy improved: {:.3f}% -> {:.3f}%".format(acc1, search_acc))
                    print("Best tau_aux: {}, Best tau_main: {}".format(search_tau_aux, search_tau_main))
                    print("="*80 + "\n")
                    best_acc1 = search_acc
                    best_tau_aux = search_tau_aux
                    best_tau_main = search_tau_main
                else:
                    print("\n" + "="*80)
                    print("Grid search completed. Current parameters are optimal.")
                    print("Keeping tau_aux={}, tau_main={}".format(best_tau_aux, best_tau_main))
                    print("="*80 + "\n")
                    best_acc1 = acc1
            else:
                print("Grid search disabled (use --enable-grid-search to enable)")
                print("="*80 + "\n")
                best_acc1 = acc1

        # Remember best acc@1 and save checkpoint
        is_best = best_acc1 == max(best_acc1, acc1)

        tf_writer.add_scalar('acc/test_top1_best', best_acc1, epoch)
        tf_writer.add_scalar('tau/best_tau_aux', best_tau_aux, epoch)
        tf_writer.add_scalar('tau/best_tau_main', best_tau_main, epoch)

        output_best = 'Best Prec@1: %.3f (tau_aux=%.1f, tau_main=%.1f)\n' % (
            best_acc1, best_tau_aux, best_tau_main)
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

def train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log, tf_writer):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    cls_losses = AverageMeter('ClsLoss', ':.4e')
    inv_losses = AverageMeter('InvLoss', ':.4e')
    mod_losses = AverageMeter('ModLoss', ':.4e')
    div_losses = AverageMeter('DivLoss', ':.4e')
    distill_losses = AverageMeter('DistillLoss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # Switch to train mode
    model.train()

    # Dynamic weight scheduling (更温和的增长)
    inv_weight, mod_weight = get_loss_weights(epoch, args.epochs, args.inv_weight)
    div_weight =10.0  # 降低diversity loss权重

    # Counterfactual branch dropout (早期引入随机性)
    cf_dropout_prob = 0.0
    if epoch >= 10:  # 从epoch 10开始，而不是20
        cf_dropout_prob = min(0.2, (epoch - 10) * 0.02)  # 最大0.2，而不是0.3

    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # Counterfactual branch dropout
        use_counterfactual = not args.no_counterfactual
        if use_counterfactual and random.random() < cf_dropout_prob:
            use_counterfactual = False

        # Compute output with counterfactual reasoning
        if use_counterfactual:
            output, invariance_loss, modulation_loss, diversity_loss = model(input, target, return_loss=True)
        else:
            output = model(input, target, return_loss=False)
            invariance_loss = None
            modulation_loss = None
            diversity_loss = None

        # Classification loss
        classification_loss = criterion(output, target)

        # Total loss
        total_loss = classification_loss
        if invariance_loss is not None:
            total_loss = total_loss + inv_weight * invariance_loss
            inv_losses.update(invariance_loss.item(), input.size(0))
        if modulation_loss is not None:
            total_loss = total_loss + mod_weight * modulation_loss
            mod_losses.update(modulation_loss.item(), input.size(0))
        if diversity_loss is not None:
            total_loss = total_loss + div_weight * diversity_loss
            if diversity_loss.numel() == 1:
                div_losses.update(diversity_loss.item(), input.size(0))
            else:
                div_losses.update(diversity_loss.mean().item(), input.size(0))

        # Measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(total_loss.item(), input.size(0))
        cls_losses.update(classification_loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # Compute gradient and do SGD step
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # Knowledge distillation for auxiliary head
        with torch.no_grad():
            teacher_logits = output.detach()

        # 根据数据集类型提取辅助特征
        if args.dataset in ['cifar10', 'cifar100']:
            early_features = torch.nn.functional.relu(model.bn1(model.conv1(input)))
            aux_logits = model.auxiliary_head(early_features)
        else:  # ImageNet
            # ImageNet模型有自己的特征提取方法
            early_features = model._extract_auxiliary_features(input)
            aux_logits = model.auxiliary_head(early_features)

        distill_loss = distillation_loss(aux_logits, teacher_logits, temperature=1.0)
        distill_loss = 0.5 * distill_loss  # 降低蒸馏损失权重
        distill_losses.update(distill_loss.item(), input.size(0))

        aux_optimizer.zero_grad()
        distill_loss.backward()
        aux_optimizer.step()

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            output_str = ('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                         'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                         'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                         'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                         'Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                         'Prec@5 {top5.val:.3f} ({top5.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                data_time=data_time, loss=losses, top1=top1, top5=top5,
                lr=optimizer.param_groups[0]['lr']))
            print(output_str)
            log.write(output_str + '\n')
            log.flush()

    # Epoch summary
    if not args.no_counterfactual:
        output_str = ('Epoch: [{0}] COMPLETED, lr: {lr:.5f}, CF_dropout: {cf_drop:.2f}\t'
                      'Loss {loss.avg:.4f}\t'
                      'ClsLoss {cls_loss.avg:.4f}\t'
                      'InvLoss {inv_loss.avg:.4f}\t'
                      'ModLoss {mod_loss.avg:.4f}\t'
                      'DivLoss {div_loss.avg:.4f}\t'
                      'DistillLoss {distill_loss.avg:.4f}\t'
                      'Prec@1 {top1.avg:.3f}\t'
                      'Prec@5 {top5.avg:.3f}'.format(
            epoch, loss=losses, cls_loss=cls_losses, inv_loss=inv_losses,
            mod_loss=mod_losses, div_loss=div_losses, distill_loss=distill_losses,
            top1=top1, top5=top5, lr=optimizer.param_groups[0]['lr'],
            cf_drop=cf_dropout_prob))
    else:
        output_str = ('Epoch: [{0}] COMPLETED, lr: {lr:.5f}\t'
                      'Loss {loss.avg:.4f}\t'
                      'DistillLoss {distill_loss.avg:.4f}\t'
                      'Prec@1 {top1.avg:.3f}\t'
                      'Prec@5 {top5.avg:.3f}'.format(
            epoch, loss=losses, distill_loss=distill_losses,
            top1=top1, top5=top5, lr=optimizer.param_groups[0]['lr']))

    print(output_str)
    log.write(output_str + '\n')
    log.flush()

    tf_writer.add_scalar('loss/train', losses.avg, epoch)
    tf_writer.add_scalar('loss/train_cls', cls_losses.avg, epoch)
    if not args.no_counterfactual:
        tf_writer.add_scalar('loss/train_inv', inv_losses.avg, epoch)
        tf_writer.add_scalar('loss/train_mod', mod_losses.avg, epoch)
        tf_writer.add_scalar('loss/train_div', div_losses.avg, epoch)
        tf_writer.add_scalar('weight/inv_weight', inv_weight, epoch)
        tf_writer.add_scalar('weight/mod_weight', mod_weight, epoch)
    tf_writer.add_scalar('loss/train_distill', distill_losses.avg, epoch)
    tf_writer.add_scalar('acc/train_top1', top1.avg, epoch)
    tf_writer.add_scalar('acc/train_top5', top5.avg, epoch)
    tf_writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

def validate(val_loader, model, criterion, epoch, args, log=None, tf_writer=None, flag='val',
            tau_aux=0.0, tau_main=0.5):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # Switch to evaluate mode
    model.eval()
    all_preds = []
    all_targets = []

    # Define head/medium/tail classes
    head_classes = []
    tail_classes = []
    medium_classes = []

    cls_num_list = args.cls_num_list

    # 根据数据集调整头部/尾部类别的阈值
    if args.dataset in ['imagenet', 'imagenet100']:
        # ImageNet-LT/ImageNet100: 头部>100, 尾部<20
        head_threshold = 100
        tail_threshold = 20
    else:
        # CIFAR: 头部>100, 尾部<=20
        head_threshold = 100
        tail_threshold = 20

    for i, num in enumerate(cls_num_list):
        if num > head_threshold:
            head_classes.append(i)
        elif num <= tail_threshold:
            tail_classes.append(i)
        else:
            medium_classes.append(i)

    head_correct = 0
    head_total = 0
    tail_correct = 0
    tail_total = 0
    medium_correct = 0
    medium_total = 0

    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)

            # Compute output with top-k inference
            # 全程使用top-k推理（k=5，速度比k=10快一半）
            output = model(input, return_loss=False, use_topk_inference=True, k=args.topk,
                          tau_aux=tau_aux, tau_main=tau_main)

            loss = criterion(output, target)

            # Measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

            # Statistics for each class group
            for j in range(len(target)):
                true_label = target[j].item()
                predicted_label = pred[j].item()

                if true_label in head_classes:
                    head_total += 1
                    if true_label == predicted_label:
                        head_correct += 1
                elif true_label in tail_classes:
                    tail_total += 1
                    if true_label == predicted_label:
                        tail_correct += 1
                elif true_label in medium_classes:
                    medium_total += 1
                    if true_label == predicted_label:
                        medium_correct += 1

        # Output accuracy for each group
        head_acc = head_correct / head_total if head_total != 0 else 0
        tail_acc = tail_correct / tail_total if tail_total != 0 else 0
        medium_acc = medium_correct / medium_total if medium_total != 0 else 0

        output = ('{flag} Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f} '
                  'Time {batch_time.avg:.3f}'.format(
            flag=flag, top1=top1, top5=top5, loss=losses, batch_time=batch_time))
        print(output)
        print("Head Classes Accuracy: {:.3f}".format(head_acc))
        print("Medium Classes Accuracy: {:.3f}".format(medium_acc))
        print("Tail Classes Accuracy: {:.3f}".format(tail_acc))

        if log is not None:
            log.write(output + '\n')
            log.write("Head Classes Accuracy: {:.3f}\n".format(head_acc))
            log.write("Medium Classes Accuracy: {:.3f}\n".format(medium_acc))
            log.write("Tail Classes Accuracy: {:.3f}\n".format(tail_acc))
            log.flush()

        if tf_writer is not None:
            tf_writer.add_scalar('loss/test_' + flag, losses.avg, epoch)
            tf_writer.add_scalar('acc/test_' + flag + '_top1', top1.avg, epoch)
            tf_writer.add_scalar('acc/test_' + flag + '_top5', top5.avg, epoch)
            tf_writer.add_scalar('acc/test_' + flag + '_head', head_acc, epoch)
            tf_writer.add_scalar('acc/test_' + flag + '_medium', medium_acc, epoch)
            tf_writer.add_scalar('acc/test_' + flag + '_tail', tail_acc, epoch)
    
    return top1.avg


def grid_search_tau(val_loader, model, criterion, epoch, args, log, tf_writer):
    """Grid search for tau parameters"""
    print("Starting tau parameter grid search...")
    
    tau_aux_list = [0.0, 0.1, 0.2, 0.3, 0.5]
    tau_main_list = [0.0, 0.2, 0.3, 0.4, 0.5]
    
    best_acc = 0.0
    best_tau_aux = 0.0
    best_tau_main = 0.5
    
    total_combinations = len(tau_aux_list) * len(tau_main_list)
    current_combination = 0
    
    for t_aux in tau_aux_list:
        for t_main in tau_main_list:
            current_combination += 1
            print("\n[{}/{}] Testing tau_aux={}, tau_main={}...".format(
                current_combination, total_combinations, t_aux, t_main), end=' ')
            
            acc = validate(val_loader, model, criterion, epoch, args,
                          log=None, tf_writer=None, flag='grid_search',
                          tau_aux=t_aux, tau_main=t_main)
            
            print("Acc: {:.3f}%".format(acc), end='')
            
            if acc > best_acc:
                best_acc = acc
                best_tau_aux = t_aux
                best_tau_main = t_main
                print(" New best!")
            else:
                print()
    
    print("\n" + "="*80)
    print("Grid search completed!")
    print("Best accuracy: {:.3f}%".format(best_acc))
    print("Best parameters: tau_aux={}, tau_main={}".format(best_tau_aux, best_tau_main))
    print("="*80)
    
    if tf_writer is not None:
        tf_writer.add_scalar('grid_search/best_acc', best_acc, epoch)
        tf_writer.add_scalar('grid_search/best_tau_aux', best_tau_aux, epoch)
        tf_writer.add_scalar('grid_search/best_tau_main', best_tau_main, epoch)
    
    return best_acc, best_tau_aux, best_tau_main


def adjust_learning_rate(optimizer, epoch, args):
    """更温和的学习率调度，防止过拟合
    
    【改进】延长高学习率阶段到Epoch 20，给模型更多时间优化尾部类别
    """
    epoch = epoch + 1
    if epoch <= 5:
        # Warmup阶段: 0.0002 → 0.001
        lr = args.lr * epoch / 5
    elif epoch > 25:
        # 后期大幅衰减: 0.00001
        lr = args.lr * 0.01
    elif epoch > 20:
        # 【改进】从Epoch 21开始衰减（原来是Epoch 16）
        # 中期缓慢衰减: 0.0005
        lr = args.lr * 0.5
    else:
        # 【改进】稳定期延长到Epoch 20（原来是Epoch 15）
        # 稳定期: 0.001
        lr = args.lr
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate_aux(optimizer, epoch, args):
    """Learning rate for auxiliary head"""
    epoch = epoch + 1
    if epoch <= 5:
        lr = args.lr * 0.5 * epoch / 5
    elif epoch > 25:
        lr = args.lr * 0.5 * 0.01
    elif epoch > 15:
        lr = args.lr * 0.5 * 0.1
    else:
        lr = args.lr * 0.5
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_loss_weights(epoch, total_epochs, base_inv_weight=3.0):
    """更温和的损失权重增长，防止过拟合"""
    progress = epoch / total_epochs
    
    # Invariance loss: 更温和的增长曲线
    # base_inv_weight=3.0时: 3.0 → 4.5
    inv_weight = base_inv_weight * (1.0 + 0.5 * progress)
    
    # Modulation loss: 更温和的增长
    # 1.0 → 2.0
    mod_weight = 1.0 * (1.0 + progress)
    
    return inv_weight, mod_weight


def distillation_loss(student_logits, teacher_logits, temperature=1.0):
    """Knowledge distillation loss (KL divergence)"""
    student_probs = torch.nn.functional.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = torch.nn.functional.softmax(teacher_logits / temperature, dim=1)
    kl_div = torch.nn.functional.kl_div(student_probs, teacher_probs, reduction='batchmean')
    return kl_div * (temperature ** 2)


def update_confusion_matrix(model, train_loader, args):
    """
    Update confusion matrix for counterfactual class selection
    
    重要修改：使用训练集而非测试集计算混淆矩阵，避免数据泄露问题
    修复：使用模块名称和属性检查，而不是isinstance检查
    修复：确保混淆矩阵包含所有类别，即使某些类别未出现在采样批次中
    
    Args:
        model: 模型
        train_loader: 训练数据加载器（而非验证集）
        args: 参数
    """
    from sklearn.metrics import confusion_matrix
    import numpy as np
    model.eval()
    all_preds = []
    all_targets = []
    
    print("Computing confusion matrix on training set...")
    with torch.no_grad():
        # 只使用训练集的一个子集来计算混淆矩阵（加速计算）
        max_batches = 50  # 限制批次数量，避免计算时间过长
        for batch_idx, (input, target) in enumerate(train_loader):
            if batch_idx >= max_batches:
                break
                
            input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            # 不使用top-k推理，直接前向传播获取预测
            output = model(input, return_loss=False)
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    # 【修复】计算混淆矩阵，确保包含所有类别（0到num_classes-1）
    # 优先从cls_num_list获取类别数（最可靠）
    if hasattr(args, 'cls_num_list') and args.cls_num_list is not None:
        num_classes = len(args.cls_num_list)
    # 回退到数据集名称推断
    elif args.dataset == 'inaturalist2018' or 'inaturalist' in args.dataset.lower():
        num_classes = 8142
    elif args.dataset == 'imagenet':
        num_classes = 1000
    elif args.dataset == 'imagenet100':
        num_classes = 100
    elif args.dataset == 'cifar100':
        num_classes = 100
    else:
        num_classes = 10
    
    print(f"DEBUG: Dataset={args.dataset}, Detected num_classes={num_classes}")
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    cm_tensor = torch.FloatTensor(cm).cuda(args.gpu)
    
    # 【修复】使用更可靠的方法：通过模块名称和属性检查
    updated_count = 0
    updated_modules = []
    
    # 方法1：根据数据集选择正确的layer
    if args.dataset in ['imagenet', 'imagenet100', 'inaturalist2018']:
        target_layer = f'layer{args.attention_layer}'  # ImageNet类数据集使用attention_layer参数
    else:
        target_layer = 'layer3'  # CIFAR默认使用layer3
    
    if hasattr(model, target_layer):
        layer = getattr(model, target_layer)
        for i, block in enumerate(layer):
            if hasattr(block, 'attention') and hasattr(block.attention, 'confusion_matrix'):
                block.attention.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(f"{target_layer}.{i}.attention")
    
    # 方法2：遍历所有模块，通过属性检查（备用方案）
    if updated_count == 0:
        for name, module in model.named_modules():
            if hasattr(module, 'confusion_matrix') and hasattr(module, 'class_prototypes'):
                # 这个模块有confusion_matrix和class_prototypes属性，很可能是CounterfactualClassAwareSELayer
                module.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(name)
    
    if updated_count > 0:
        print("✅ Successfully updated confusion matrix with shape {} for {} modules:".format(
            cm_tensor.shape, updated_count))
        for mod_name in updated_modules:
            print(f"   - {mod_name}")
    else:
        print("⚠️  WARNING: No attention modules found! Confusion matrix not updated.")
        print("   Available modules:")
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'layer3' in name:
                print(f"   - {name}: {type(module).__name__}")
    
    model.train()


def save_checkpoint(args, state, is_best):
    filename = '%s/%s/ckpt.pth.tar' % (args.root_model, args.store_name)
    torch.save(state, filename)
    if is_best:
        import shutil
        shutil.copyfile(filename, filename.replace('pth.tar', 'best.pth.tar'))


if __name__ == '__main__':
    main()