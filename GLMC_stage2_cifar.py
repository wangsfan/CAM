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
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from tensorboardX import SummaryWriter
from utils import *
from imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from losses import LDAMLoss, FocalLoss
from models import GLMC_resnet_cifar
from models.resnet_cifar import CounterfactualClassAwareSELayer
import math

parser = argparse.ArgumentParser(description='GLMC Stage 2 Finetuning with Counterfactual Attention')
parser.add_argument('--dataset', default='cifar100', help='dataset setting')
parser.add_argument('--arch', default='resnet32_glmc', type=str,
                    help='model architecture (resnet32_glmc for GLMC compatibility)')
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
                    default="/home/xiejiangna/code_exercise/GLMC-main/GLMC-2023/GLMC-CVPR2023/output/dataset: cifar100#arch: resnet32#imbanlance_rate: 0.01#2026-01-27 19:48:36/ckpt.best.pth.tar",
                    type=str, metavar='PATH',
                    help='path to GLMC stage 1 best checkpoint')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=0, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_GLMC_stage2')
parser.add_argument('--root_model', type=str, default='checkpoint_GLMC_stage2')

# Stage 2 specific arguments
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation study: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation study: Use class-agnostic modulation (shared vector)')
parser.add_argument('--inv-weight', default=3.0, type=float,
                    help='weight for invariance loss (降低以保持分类损失主导)')
parser.add_argument('--no-counterfactual', action='store_true', default=False,
                    help='Disable counterfactual reasoning (ablation study)')
parser.add_argument('--topk', default=10, type=int,
                    help='Number of top-k candidates for inference (default: 10)')
parser.add_argument('--base-width', default=64, type=int,
                    help='Base width for ResNet (64 for GLMC, 16 for standard)')

best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.0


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
    num_classes = 100 if args.dataset == 'cifar100' else 10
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
    else:
        raise ValueError("Unsupported dataset: {}".format(args.dataset))
    cls_num_list = train_dataset_temp.get_cls_num_list()

    # Create model with GLMC-compatible width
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

                # Skip GLMC-specific heads that we don't need
                if 'fc_cb' in k or 'projection_head' in k or 'contrast_head' in k:
                    # Map fc_cb to linear (use GLMC's class-balanced head)
                    if 'fc_cb' in k:
                        new_k = k.replace('fc_cb', 'linear')
                        new_state_dict[new_k] = v
                    continue

                # Map fc to linear if needed
                if k.startswith('fc.'):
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
    for name, param in model.named_parameters():
        if 'auxiliary_head' in name:
            auxiliary_params.append(param)
            param.requires_grad = True
        elif 'attention' in name or 'prototype' in name or 'class_modulation' in name:
            attention_params.append(param)
            param.requires_grad = True
        elif 'layer3' in name:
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
    else:
        warnings.warn('Dataset is not listed')
        return

    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)

    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=100, shuffle=False,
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
        # Update confusion matrix every 5 epochs
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print("Updating confusion matrix at epoch {}...".format(epoch))
            update_confusion_matrix(model, val_loader, args)

        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)

        # Train for one epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log_training, tf_writer)

        # Evaluate on validation set
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer,
                        tau_aux=best_tau_aux, tau_main=best_tau_main)

        # Grid search for tau parameters if new best accuracy
        if acc1 > best_acc1:
            print("\n" + "=" * 80)
            print("New best accuracy: {:.3f}% (previous: {:.3f}%)".format(acc1, best_acc1))
            # print("Starting tau parameter grid search...")
            print("=" * 80 + "\n")

            best_acc1 = acc1

            # search_acc, search_tau_aux, search_tau_main = grid_search_tau(
            #     val_loader, model, criterion, epoch, args, log_testing, tf_writer)
            #
            # if search_acc > acc1:
            #     print("\n" + "=" * 80)
            #     print("Grid search found better parameters!")
            #     print("Accuracy improved: {:.3f}% -> {:.3f}%".format(acc1, search_acc))
            #     print("Best tau_aux: {}, Best tau_main: {}".format(search_tau_aux, search_tau_main))
            #     print("=" * 80 + "\n")
            #     best_acc1 = search_acc
            #     best_tau_aux = search_tau_aux
            #     best_tau_main = search_tau_main
            # else:
            #     print("\n" + "=" * 80)
            #     print("Grid search completed. Current parameters are optimal.")
            #     print("Keeping tau_aux={}, tau_main={}".format(best_tau_aux, best_tau_main))
            #     print("=" * 80 + "\n")
            #     best_acc1 = acc1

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
    div_weight = 5.0  # 降低diversity loss权重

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

        early_features = torch.nn.functional.relu(model.bn1(model.conv1(input)))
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
    for i, num in enumerate(cls_num_list):
        if num > 100:
            head_classes.append(i)
        elif num <= 20:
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

    print("\n" + "=" * 80)
    print("Grid search completed!")
    print("Best accuracy: {:.3f}%".format(best_acc))
    print("Best parameters: tau_aux={}, tau_main={}".format(best_tau_aux, best_tau_main))
    print("=" * 80)

    if tf_writer is not None:
        tf_writer.add_scalar('grid_search/best_acc', best_acc, epoch)
        tf_writer.add_scalar('grid_search/best_tau_aux', best_tau_aux, epoch)
        tf_writer.add_scalar('grid_search/best_tau_main', best_tau_main, epoch)

    return best_acc, best_tau_aux, best_tau_main


def adjust_learning_rate(optimizer, epoch, args):
    """更温和的学习率调度，防止过拟合"""
    epoch = epoch + 1
    if epoch <= 5:
        # Warmup阶段: 0.0002 → 0.001
        lr = args.lr * epoch / 5
    elif epoch > 25:
        # 后期大幅衰减: 0.00001
        lr = args.lr * 0.01
    elif epoch > 15:
        # 中期衰减: 0.0001
        lr = args.lr * 0.1
    else:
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


def update_confusion_matrix(model, val_loader, args):
    """Update confusion matrix for counterfactual class selection"""
    from sklearn.metrics import confusion_matrix
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for input, target in val_loader:
            input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            output = model(input, return_loss=False)
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    cm = confusion_matrix(all_targets, all_preds)
    cm_tensor = torch.FloatTensor(cm).cuda(args.gpu)

    for module in model.modules():
        if isinstance(module, CounterfactualClassAwareSELayer):
            module.confusion_matrix = cm_tensor
            print("Updated confusion matrix with shape {}".format(cm_tensor.shape))

    model.train()


def save_checkpoint(args, state, is_best):
    filename = '%s/%s/ckpt.pth.tar' % (args.root_model, args.store_name)
    torch.save(state, filename)
    if is_best:
        import shutil
        shutil.copyfile(filename, filename.replace('pth.tar', 'best.pth.tar'))


if __name__ == '__main__':
    main()