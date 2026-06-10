"""
Stage 2 Finetuning for LDAM-DRW on iNaturalist2018 with Counterfactual Class-Aware Attention

This script loads CUDA_LTR's LDAM-DRW pretrained checkpoint and finetunes with:
1. Counterfactual class-aware channel attention
2. Invariance loss + Modulation loss + Diversity loss
3. Top-K inference with auxiliary head
4. Logits adjustment for long-tail debiasing
"""

import argparse
import os
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
from utils import *
from imbalance_inaturalist import iNaturalist18, get_inaturalist_transforms
from losses import LDAMLoss, FocalLoss
from models.resnet50_imagenet_ldam import resnet50_imagenet_ldam
import math
import torch.nn.functional as F
from thop import profile, clever_format
import datetime
import time

parser = argparse.ArgumentParser(description='LDAM-DRW iNaturalist2018 Stage 2 Finetuning')
parser.add_argument('--dataset', default='inaturalist', help='dataset setting')
parser.add_argument('--arch', default='resnet50', type=str, help='model architecture')
parser.add_argument('--loss_type', default="LDAM", type=str, help='loss type')
parser.add_argument('--exp_str', default='LDAM_stage2', type=str, help='experiment identifier')
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 8)')
parser.add_argument('--epochs', default=30, type=int, metavar='N',
                    help='number of total epochs to run in stage 2')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N', help='mini-batch size')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                    metavar='LR', help='initial learning rate for stage 2', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                    metavar='W', help='weight decay (default: 5e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=50, type=int,
                    metavar='N', help='print frequency (default: 50)')
parser.add_argument('--resume',
                    default="/home/xiejiangna/code_exercise/CUDA_LTR-main/large_scale/checkpoint/inat_resnet50_LDAM_DRW_vanilla_0.01_0_0.5_0/ckpt.best.pth.tar",
                    type=str, metavar='PATH',
                    help='path to LDAM-DRW stage 1 best checkpoint')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=1, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_LDAM_stage2_inat')
parser.add_argument('--root_model', type=str, default='checkpoint_LDAM_stage2_inat')

# iNaturalist2018-specific arguments
parser.add_argument('--inaturalist-root',
                    default="/home/six_Tela_Byte_Disk/dataSet/iNaturalist2018/",
                    type=str, help='iNaturalist2018 data root directory')
parser.add_argument('--inaturalist-train-txt', default='./data_txt/iNaturalist18_train.txt',
                    type=str, help='iNaturalist2018 train txt file')
parser.add_argument('--inaturalist-val-txt', default='./data_txt/iNaturalist18_val.txt',
                    type=str, help='iNaturalist2018 val txt file')

# Stage 2 specific arguments
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation study: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation study: Use class-agnostic modulation (shared vector)')
parser.add_argument('--inv-weight', default=3.0, type=float,
                    help='weight for invariance loss')
parser.add_argument('--no-counterfactual', action='store_true', default=False,
                    help='Disable counterfactual reasoning (ablation study)')
parser.add_argument('--topk', default=5, type=int,
                    help='Number of top-k candidates for inference (default: 5)')
parser.add_argument('--distill-weight', default=1.0, type=float,
                    help='weight for auxiliary head distillation loss')
parser.add_argument('--distill-temp', default=1.0, type=float,
                    help='temperature for knowledge distillation')
parser.add_argument('--attention-layer', default=4, type=int,
                    help='Which layer to insert attention (1, 2, 3, 4)')
parser.add_argument('--attention-blocks', default="1,2", type=str,
                    help='Which blocks in the layer to use attention (e.g., "1,2" or "0,1")')
parser.add_argument('--auxiliary-head-layer', default='early', type=str,
                    help='Which layer to extract features for auxiliary head (early, 1, 2, 3, 4)')
parser.add_argument('--enable-grid-search', action='store_true', default=False,
                    help='Enable tau parameter grid search when finding new best accuracy')

best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.5

def main():
    args = parser.parse_args()
    
    # Modify store name to distinguish different experiments
    method_str = 'LDAM_counterfactual' if not args.no_counterfactual else 'LDAM_baseline'
    if args.pure_se:
        method_str += '_pure_se'
    if args.class_agnostic:
        method_str += '_agnostic'
    
    args.store_name = '_'.join([args.dataset, args.arch, args.loss_type, method_str, args.exp_str])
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
    print("=> creating model '{}' with counterfactual reasoning for iNaturalist2018".format(args.arch))
    num_classes = 8142  # iNaturalist2018 has 8142 classes
    use_norm = True  # LDAM使用NormedLinear
    
    # Get class frequency information
    print("Loading iNaturalist2018 dataset to get class frequencies...")
    train_dataset_temp = iNaturalist18(root=args.inaturalist_root, txt=args.inaturalist_train_txt,
                                      transform=None, train=True)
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
    
    # Create model
    model = resnet50_imagenet_ldam(
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=True,
        class_frequencies=cls_num_list,
        use_modulation=not args.pure_se,
        class_agnostic=args.class_agnostic,
        use_counterfactual=not args.no_counterfactual,
        use_auxiliary_head=True,
        attention_layer=args.attention_layer,
        attention_blocks=attention_blocks,
        auxiliary_head_layer=auxiliary_head_layer)
    
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # 计算params和flops
    print("\n" + "=" * 80)
    print("Calculating Model Params and FLOPs for iNaturalist2018...")
    try:
        # 注意：ImageNet 的输入尺寸是 224x224
        dummy_input = torch.randn(1, 3, 224, 224).cuda(args.gpu if args.gpu is not None else 0)
        # 传入虚拟 target 激活类调制分支
        dummy_target = torch.randint(0, num_classes, (1,)).cuda(args.gpu if args.gpu is not None else 0)

        # 提取基础模型
        base_model = model.module if isinstance(model, torch.nn.DataParallel) else model

        base_model.eval()
        macs, params = profile(base_model, inputs=(dummy_input, dummy_target), verbose=False)
        base_model.train()  # 恢复为训练模式

        flops_str, params_str = clever_format([macs, params], "%.3f")

        print(f"Model Architecture: {args.arch}")
        print(f"Total Params: {params_str}")
        print(f"Total FLOPs (MACs): {flops_str}")
    except Exception as e:
        print(f"Failed to calculate Params/FLOPs: {e}")
    print("=" * 80 + "\n")
    # ====================================================================
    
    # Load LDAM-DRW Stage 1 checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading LDAM-DRW checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location='cuda:0')
            
            # Handle state dict mapping
            state_dict = checkpoint['state_dict']
            new_state_dict = {}
            
            # Remove 'module.' prefix if exists
            for k, v in state_dict.items():
                if k.startswith('module.'):
                    k = k[7:]
                new_state_dict[k] = v
            
            # Load weights (strict=False to allow new attention modules)
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            print("=> loaded checkpoint (epoch {})".format(checkpoint['epoch']))
            print("Missing keys (expected for new attention modules): {}".format(len(missing_keys)))
            print("Unexpected keys: {}".format(len(unexpected_keys)))
            if len(missing_keys) > 0:
                print("Missing keys sample:", missing_keys[:5])
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return
    
    # Freeze and unfreeze parameters
    attention_params = []
    backbone_params = []
    auxiliary_params = []
    
    for name, param in model.named_parameters():
        if 'auxiliary_head' in name:
            auxiliary_params.append(param)
            param.requires_grad = True
        elif 'attention' in name or 'prototype' in name or 'class_modulation' in name:
            attention_params.append(param)
            param.requires_grad = True
        elif f'layer{args.attention_layer}' in name:
            backbone_params.append(param)
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    print(f"Trainable attention parameters: {len(attention_params)}")
    print(f"Trainable backbone parameters: {len(backbone_params)}")
    print(f"Trainable auxiliary head parameters: {len(auxiliary_params)}")
    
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
    
    # Data loading code - 使用iNaturalist标准增强
    transform_train = get_inaturalist_transforms(train=True, input_size=224)
    transform_val = get_inaturalist_transforms(train=False, input_size=224)
    
    train_dataset = iNaturalist18(root=args.inaturalist_root, txt=args.inaturalist_train_txt,
                                 transform=transform_train, train=True)
    val_dataset = iNaturalist18(root=args.inaturalist_root, txt=args.inaturalist_val_txt,
                               transform=transform_val, train=False)
    
    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=100, shuffle=False,
        num_workers=args.workers, pin_memory=True)
    
    # init log for training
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
        warnings.warn('Loss type is not listed')
        return


    total_start_time = time.time()
    start_time_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f"\n{'=' * 80}")
    print(f"🚀 iNaturalist2018 Training started at: {start_time_str}")
    print(f"{'=' * 80}\n")
    if log_testing is not None:
        log_testing.write(f"Training started at: {start_time_str}\n")
    
    for epoch in range(args.start_epoch, args.epochs):
        # Update confusion matrix every 5 epochs (on training set)
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print(f"Updating confusion matrix at epoch {epoch} (on training set)...")
            update_confusion_matrix(model, train_loader, args)
        
        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)
        
        # train for one epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, 
              log_training, tf_writer)
        
        # evaluate on validation set
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)
        
        # Grid search for tau parameters if new best accuracy
        if acc1 > best_acc1 and args.enable_grid_search:
            print(f"\n{'='*80}")
            print(f"🎉 New best accuracy: {acc1:.3f}% (previous: {best_acc1:.3f}%)")
            print(f"Starting tau parameter grid search...")
            print(f"{'='*80}\n")
            
            search_acc, search_tau_aux, search_tau_main = grid_search_tau(
                val_loader, model, criterion, epoch, args, log_testing, tf_writer)
            
            if search_acc > acc1:
                print(f"\n✨ Grid search found better parameters!")
                print(f"Accuracy improved: {acc1:.3f}% → {search_acc:.3f}%")
                print(f"Best tau_aux: {search_tau_aux}, Best tau_main: {search_tau_main}\n")
                best_acc1 = search_acc
                best_tau_aux = search_tau_aux
                best_tau_main = search_tau_main
            else:
                best_acc1 = acc1
        else:
            best_acc1 = max(best_acc1, acc1)
        
        # remember best acc@1 and save checkpoint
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

    total_end_time = time.time()
    total_duration_sec = total_end_time - total_start_time

    # 格式化为 时:分:秒
    duration_str = str(datetime.timedelta(seconds=int(total_duration_sec)))
    end_time_str = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    summary_str = (
        f"\n{'=' * 80}\n"
        f"🏁 iNaturalist2018 Training Completed!\n"
        f"End Time: {end_time_str}\n"
        f"Total Time Elapsed: {duration_str}\n"
        f"Best Top-1 Accuracy: {best_acc1:.3f}%\n"
        f"Best tau_aux: {best_tau_aux}, Best tau_main: {best_tau_main}\n"
        f"{'=' * 80}\n"
    )

    print(summary_str)
    if log_testing is not None:
        log_testing.write(summary_str)
        log_testing.flush()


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
    
    model.train()
    
    # Dynamic weight scheduling
    inv_weight, mod_weight = get_loss_weights(epoch, args.epochs, args.inv_weight)
    div_weight = 10.0
    
    # Counterfactual dropout probability
    cf_dropout_prob = 0.0
    if epoch >= 20:
        cf_dropout_prob = min(0.3, (epoch - 20) * 0.03)
    
    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        
        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)
        
        # Counterfactual dropout
        use_counterfactual = not args.no_counterfactual
        if use_counterfactual and random.random() < cf_dropout_prob:
            use_counterfactual = False
        
        # Forward pass
        if use_counterfactual:
            output, invariance_loss, modulation_loss, diversity_loss = model(
                input, target, return_loss=True)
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
        
        # Measure accuracy
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(total_loss.item(), input.size(0))
        cls_losses.update(classification_loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))
        
        # Backward and optimize
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        
        # Auxiliary head distillation
        with torch.no_grad():
            teacher_logits = output.detach()
        
        early_features = torch.nn.functional.relu(model.bn1(model.conv1(input)))
        aux_logits = model.auxiliary_head(early_features)
        
        distill_loss = distillation_loss(aux_logits, teacher_logits,
                                         temperature=args.distill_temp)
        distill_loss = args.distill_weight * distill_loss
        distill_losses.update(distill_loss.item(), input.size(0))
        
        aux_optimizer.zero_grad()
        distill_loss.backward()
        aux_optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if i % args.print_freq == 0:
            output_str = ('Epoch: [{0}][{1}/{2}], lr: {lr:.5f}\t'
                         'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                         'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                         'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                epoch, i, len(train_loader), batch_time=batch_time,
                loss=losses, top1=top1, lr=optimizer.param_groups[0]['lr']))
            print(output_str)
            log.write(output_str + '\n')
            log.flush()
    
    # Epoch summary
    tf_writer.add_scalar('loss/train', losses.avg, epoch)
    tf_writer.add_scalar('loss/train_cls', cls_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_inv', inv_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_mod', mod_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_div', div_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_distill', distill_losses.avg, epoch)
    tf_writer.add_scalar('acc/train_top1', top1.avg, epoch)
    tf_writer.add_scalar('acc/train_top5', top5.avg, epoch)
    tf_writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)


def validate(val_loader, model, criterion, epoch, args, log, tf_writer, tau_aux=0.0, tau_main=0.5):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            # Use top-k inference
            output = model(input, use_topk_inference=True, k=args.topk,
                          tau_aux=tau_aux, tau_main=tau_main)
            loss = criterion(output, target)
            
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))
            
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            if i % args.print_freq == 0:
                output_str = ('Test: [{0}/{1}]\t'
                             'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                             'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                             'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                    i, len(val_loader), batch_time=batch_time, loss=losses, top1=top1))
                print(output_str)
    
    # Compute per-class accuracy
    from sklearn.metrics import confusion_matrix as sk_confusion_matrix
    cf_matrix = sk_confusion_matrix(all_targets, all_preds)
    cls_cnt = cf_matrix.sum(axis=1)
    cls_hit = np.diag(cf_matrix)
    cls_acc = cls_hit / cls_cnt
    
    output_str = 'Test Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f}'.format(
        top1=top1, top5=top5, loss=losses)
    print(output_str)
    
    # Get training shot numbers from args
    train_shot_num = np.array(args.cls_num_list)
    many_shot = train_shot_num > 100
    medium_shot = (train_shot_num <= 100) & (train_shot_num >= 20)
    few_shot = train_shot_num < 20
    
    print("Many-shot Acc: {:.3f}".format(cls_acc[many_shot].mean() * 100))
    print("Medium-shot Acc: {:.3f}".format(cls_acc[medium_shot].mean() * 100))
    print("Few-shot Acc: {:.3f}".format(cls_acc[few_shot].mean() * 100))
    
    log.write(output_str + '\n')
    log.flush()
    
    tf_writer.add_scalar('loss/test', losses.avg, epoch)
    tf_writer.add_scalar('acc/test_top1', top1.avg, epoch)
    tf_writer.add_scalar('acc/test_top5', top5.avg, epoch)
    
    return top1.avg


def update_confusion_matrix(model, train_loader, args):
    """Update confusion matrix using training set"""
    model.eval()
    num_classes = 8142  # iNaturalist2018 has 8142 classes
    confusion_mat = torch.zeros(num_classes, num_classes).cuda(args.gpu)
    
    with torch.no_grad():
        for i, (input, target) in enumerate(train_loader):
            if i >= 100:  # Sample 100 batches
                break
            
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            output = model(input, target, return_loss=False)
            _, pred = torch.max(output, 1)
            
            for t, p in zip(target, pred):
                confusion_mat[t.long(), p.long()] += 1
    
    # Update confusion matrix in all attention modules
    for name, module in model.named_modules():
        if hasattr(module, 'confusion_matrix'):
            module.confusion_matrix = confusion_mat
    
    model.train()
    print("Confusion matrix updated successfully")


def grid_search_tau(val_loader, model, criterion, epoch, args, log, tf_writer):
    """Grid search for optimal tau parameters"""
    print("Performing grid search for tau parameters...")
    
    tau_aux_range = [0.0, 0.2, 0.5, 0.8, 1.0]
    tau_main_range = [0.0, 0.2, 0.5, 0.8, 1.0]
    
    best_acc = 0
    best_tau_aux = 0.0
    best_tau_main = 0.5
    
    for tau_aux in tau_aux_range:
        for tau_main in tau_main_range:
            acc = validate(val_loader, model, criterion, epoch, args, log, tf_writer,
                          tau_aux=tau_aux, tau_main=tau_main)
            print(f"tau_aux={tau_aux}, tau_main={tau_main}, acc={acc:.3f}")
            
            if acc > best_acc:
                best_acc = acc
                best_tau_aux = tau_aux
                best_tau_main = tau_main
    
    return best_acc, best_tau_aux, best_tau_main


def adjust_learning_rate(optimizer, epoch, args):
    """Cosine learning rate decay"""
    epoch = epoch + 1
    if epoch <= 5:
        lr = args.lr * epoch / 5
    else:
        lr = args.lr * 0.5 * (1. + math.cos(math.pi * (epoch - 5) / (args.epochs - 5)))
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate_aux(optimizer, epoch, args):
    """Learning rate decay for auxiliary head"""
    epoch = epoch + 1
    if epoch <= 5:
        lr = args.lr * 0.5 * epoch / 5
    else:
        lr = args.lr * 0.5 * 0.5 * (1. + math.cos(math.pi * (epoch - 5) / (args.epochs - 5)))
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_loss_weights(epoch, total_epochs, base_inv_weight):
    """Dynamic loss weight scheduling"""
    # Invariance loss: gradually increase
    inv_weight = base_inv_weight * min(1.0, epoch / 10)
    
    # Modulation loss: constant
    mod_weight = base_inv_weight * 0.5
    
    return inv_weight, mod_weight


def distillation_loss(student_logits, teacher_logits, temperature=1.0):
    """Knowledge distillation loss using KL divergence"""
    student_log_probs = F.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=1)
    loss = F.kl_div(student_log_probs, teacher_probs, reduction='batchmean')
    return loss * (temperature ** 2)


if __name__ == '__main__':
    main()