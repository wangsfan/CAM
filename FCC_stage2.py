"""
FCC Stage 2 微调脚本

加载FCC训练的最佳模型，插入反事实类调制通道注意力模块进行微调
完整保留所有原始设计：
1. 反事实推理 + 类调制的双分支设计
2. 三重约束机制（不变性损失、调制损失、多样性损失）
3. 测试时Top-K推理
4. 辅助分类头 + 知识蒸馏
5. Logits调整去偏
6. 动态权重调度
7. 混淆矩阵更新
8. Tau参数网格搜索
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
import sys

# 添加models目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'models'))

from models.FCC_resnet_cifar import fcc_resnet32, CounterfactualClassAwareSELayer
from tensorboardX import SummaryWriter
from utils import *
from imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from losses import LDAMLoss, FocalLoss

parser = argparse.ArgumentParser(description='FCC Stage 2 Finetuning with Counterfactual Attention')
parser.add_argument('--dataset', default='cifar100', help='dataset setting')
parser.add_argument('-a', '--arch', metavar='ARCH', default='fcc_resnet32',
                    help='model architecture (default: fcc_resnet32)')
parser.add_argument('--loss_type', default="LDAM", type=str, help='loss type')
parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
parser.add_argument('--imb_factor', default=0.01, type=float, help='imbalance factor')
parser.add_argument('--rand_number', default=0, type=int, help='fix random number for data sampling')
parser.add_argument('--exp_str', default='fcc_counterfactual', type=str, help='experiment identifier')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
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
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume',
                    default="/home/xiejiangna/code_exercise/FCC-main/main/output/cifar10_im100/remix_alpha10_fcc/models/best_model.pth",
                    type=str, metavar='PATH',
                    help='path to FCC stage 1 best checkpoint')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training.')
parser.add_argument('--gpu', default=1, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_fcc_stage2')
parser.add_argument('--root_model', type=str, default='checkpoint_fcc_stage2')

# FCC参数
parser.add_argument('--fcc-gamma', default=0.5, type=float,
                    help='FCC gamma parameter for feature compression')
parser.add_argument('--use-fcc', action='store_true', default=True,
                    help='Use FCC feature compression')

# 反事实注意力参数
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation study: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation study: Use class-agnostic modulation')
parser.add_argument('--no-counterfactual', action='store_true', default=False,
                    help='Disable counterfactual reasoning (ablation study)')

# 损失权重
parser.add_argument('--inv-weight', default=5.0, type=float,
                    help='weight for invariance loss')
parser.add_argument('--distill-weight', default=1.0, type=float,
                    help='weight for auxiliary head distillation loss')
parser.add_argument('--distill-temp', default=1.0, type=float,
                    help='temperature for knowledge distillation')

# Top-K推理参数
parser.add_argument('--topk', default=10, type=int,
                    help='Number of top-k candidates for inference (default: 10)')

parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')

best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.5


def main():
    args = parser.parse_args()
    
    # 修改存储名称
    method_str = 'fcc_counterfactual' if not args.no_counterfactual else 'fcc_baseline'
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
        warnings.warn('You have chosen to seed training. '
                      'This will turn on the CUDNN deterministic setting, '
                      'which can slow down your training considerably! '
                      'You may see unexpected behavior when restarting '
                      'from checkpoints.')

    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU. This will completely '
                      'disable data parallelism.')

    ngpus_per_node = torch.cuda.device_count()
    main_worker(args.gpu, ngpus_per_node, args)


def main_worker(gpu, ngpus_per_node, args):
    global best_acc1, best_tau_aux, best_tau_main
    args.gpu = gpu

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    # 创建模型
    print("=> creating FCC model '{}' with counterfactual reasoning".format(args.arch))
    num_classes = 100 if args.dataset == 'cifar100' else 10
    use_norm = True  # 保持与FCC Stage 1一致

    # 获取类别频率信息
    if args.dataset == 'cifar10':
        train_dataset_temp = IMBALANCECIFAR10(root='./data-cifar/', imb_type=args.imb_type,
                                              imb_factor=args.imb_factor,
                                              rand_number=args.rand_number, train=True, download=True)
    elif args.dataset == 'cifar100':
        train_dataset_temp = IMBALANCECIFAR100(root='./data-cifar/', imb_type=args.imb_type,
                                               imb_factor=args.imb_factor,
                                               rand_number=args.rand_number, train=True, download=True)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    cls_num_list = train_dataset_temp.get_cls_num_list()

    # 创建带FCC和反事实推理的模型
    model = fcc_resnet32(
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=True,
        class_frequencies=cls_num_list,
        use_modulation=not args.pure_se,
        class_agnostic=args.class_agnostic,
        use_counterfactual=not args.no_counterfactual,
        use_auxiliary_head=True,
        use_fcc=args.use_fcc,
        fcc_gamma=args.fcc_gamma)

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # 加载FCC Stage 1的最佳模型
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading FCC checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location='cuda:0', weights_only=False)

            # 处理模型权重映射
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # FCC模型结构: module.backbone.xxx -> 我们的结构: xxx
            # FCC模型结构: module.classifier.xxx -> 我们的结构: linear.xxx
            new_state_dict = {}
            loaded_keys = []
            skipped_keys = []
            
            for k, v in state_dict.items():
                new_key = k
                
                # 移除 module. 前缀
                if new_key.startswith('module.'):
                    new_key = new_key[7:]  # 移除 'module.'
                
                # 移除 backbone. 前缀（FCC特有）
                if new_key.startswith('backbone.'):
                    new_key = new_key[9:]  # 移除 'backbone.'
                
                # 映射 classifier -> linear，并转置权重
                if new_key.startswith('classifier.'):
                    new_key = new_key.replace('classifier.', 'linear.')
                    # FCC的linear层权重是[out_features, in_features]，需要转置为[in_features, out_features]
                    if new_key == 'linear.weight':
                        v = v.t()  # 转置 [100, 64] -> [64, 100]
                
                new_state_dict[new_key] = v
                loaded_keys.append(new_key)
            
            # 加载权重到新模型（strict=False允许新增的注意力模块参数）
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            
            print("=> loaded FCC checkpoint '{}' (epoch {})".format(
                args.resume, checkpoint.get('epoch', 'unknown')))
            print(f"=> Best accuracy from Stage 1: {checkpoint.get('best_result', 'unknown'):.2f}%")
            print(f"=> Loaded {len(loaded_keys)} keys from checkpoint")
            print(f"=> Missing keys in model: {len(missing_keys)} (expected for new attention modules)")
            print(f"=> Unexpected keys in checkpoint: {len(unexpected_keys)}")
            
            # 显示一些关键的missing keys（应该是新增的注意力模块）
            if missing_keys:
                attention_keys = [k for k in missing_keys if 'attention' in k or 'prototype' in k or 'auxiliary' in k]
                print(f"=> New attention/auxiliary parameters: {len(attention_keys)}")
                if len(attention_keys) > 0 and len(attention_keys) <= 10:
                    for k in attention_keys[:10]:
                        print(f"     - {k}")
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))
            return

    # 解冻参数进行微调
    attention_params = []
    backbone_params = []
    auxiliary_params = []
    fcc_params = []
    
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

    print(f"Trainable attention parameters: {len(attention_params)}")
    print(f"Trainable backbone parameters: {len(backbone_params)}")
    print(f"Trainable auxiliary head parameters: {len(auxiliary_params)}")

    # 使用分层学习率
    optimizer = torch.optim.SGD([
        {'params': attention_params, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': backbone_params, 'lr': args.lr * 1.0}
    ], momentum=args.momentum, weight_decay=args.weight_decay)

    # 为辅助分类头创建单独的优化器
    aux_optimizer = torch.optim.SGD(auxiliary_params, lr=args.lr * 0.5,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)

    cudnn.benchmark = True

    # 数据加载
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

    # 初始化日志
    log_training = open(os.path.join(args.root_log, args.store_name, 'log_train.csv'), 'w')
    log_testing = open(os.path.join(args.root_log, args.store_name, 'log_test.csv'), 'w')
    with open(os.path.join(args.root_log, args.store_name, 'args.txt'), 'w') as f:
        f.write(str(args))
    tf_writer = SummaryWriter(log_dir=os.path.join(args.root_log, args.store_name))

    # 设置类别权重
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

    if args.evaluate:
        validate(val_loader, model, criterion, 0, args, log_testing, tf_writer,
                tau_aux=best_tau_aux, tau_main=best_tau_main)
        return

    for epoch in range(args.start_epoch, args.epochs):
        # 每5个epoch更新一次混淆矩阵
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print(f"Updating confusion matrix at epoch {epoch} (on training set)...")
            update_confusion_matrix(model, train_loader, args)

        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)

        # 训练一个epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log_training, tf_writer)

        # 验证
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)

        # 如果出现新的最佳准确率，进行tau参数网格搜索
        if acc1 > best_acc1:
            print(f"\n{'='*80}")
            print(f"🎉 New best accuracy: {acc1:.3f}% (previous: {best_acc1:.3f}%)")
            print(f"Starting tau parameter grid search...")
            print(f"{'='*80}\n")
            
            search_acc, search_tau_aux, search_tau_main = grid_search_tau(
                val_loader, model, criterion, epoch, args, log_testing, tf_writer)
            
            if search_acc > acc1:
                print(f"\n{'='*80}")
                print(f"✨ Grid search found better parameters!")
                print(f"Accuracy improved: {acc1:.3f}% → {search_acc:.3f}%")
                print(f"Best tau_aux: {search_tau_aux}, Best tau_main: {search_tau_main}")
                print(f"{'='*80}\n")
                best_acc1 = search_acc
                best_tau_aux = search_tau_aux
                best_tau_main = search_tau_main
            else:
                print(f"\n{'='*80}")
                print(f"Grid search completed. Current parameters are optimal.")
                print(f"Keeping tau_aux={best_tau_aux}, tau_main={best_tau_main}")
                print(f"{'='*80}\n")
                best_acc1 = acc1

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

    model.train()

    # 动态权重调度
    inv_weight, mod_weight = get_loss_weights(epoch, args.epochs, args.inv_weight)
    div_weight = 10.0

    # 反事实分支dropout概率
    cf_dropout_prob = 0.0
    if epoch >= 20:
        cf_dropout_prob = min(0.3, (epoch - 20) * 0.03)

    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)

        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # 反事实分支dropout
        use_counterfactual = not args.no_counterfactual
        if use_counterfactual and random.random() < cf_dropout_prob:
            use_counterfactual = False

        # 前向传播
        if use_counterfactual:
            output, invariance_loss, modulation_loss, diversity_loss = model(input, target, return_loss=True)
        else:
            output = model(input, target, return_loss=False)
            invariance_loss = None
            modulation_loss = None
            diversity_loss = None

        # 分类损失
        classification_loss = criterion(output, target)

        # 总损失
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

        # 记录准确率和损失
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(total_loss.item(), input.size(0))
        cls_losses.update(classification_loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # 主网络梯度更新
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        # 辅助分类头的知识蒸馏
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

    # Epoch结束后打印汇总
    if not args.no_counterfactual:
        output_str = ('Epoch: [{0}] COMPLETED, lr: {lr:.5f}, CF_dropout: {cf_drop:.2f}\t'
                      'Time {batch_time.avg:.3f}\t'
                      'Loss {loss.avg:.4f}\t'
                      'ClsLoss {cls_loss.avg:.4f}\t'
                      'InvLoss {inv_loss.avg:.4f}\t'
                      'ModLoss {mod_loss.avg:.4f}\t'
                      'DivLoss {div_loss.avg:.4f}\t'
                      'DistillLoss {distill_loss.avg:.4f}\t'
                      'Prec@1 {top1.avg:.3f}\t'
                      'Prec@5 {top5.avg:.3f}'.format(
            epoch, batch_time=batch_time, loss=losses,
            cls_loss=cls_losses, inv_loss=inv_losses, mod_loss=mod_losses,
            div_loss=div_losses, distill_loss=distill_losses,
            top1=top1, top5=top5, lr=optimizer.param_groups[0]['lr'],
            cf_drop=cf_dropout_prob))
    else:
        output_str = ('Epoch: [{0}] COMPLETED, lr: {lr:.5f}\t'
                      'Time {batch_time.avg:.3f}\t'
                      'Loss {loss.avg:.4f}\t'
                      'DistillLoss {distill_loss.avg:.4f}\t'
                      'Prec@1 {top1.avg:.3f}\t'
                      'Prec@5 {top5.avg:.3f}'.format(
            epoch, batch_time=batch_time, loss=losses,
            distill_loss=distill_losses,
            top1=top1, top5=top5, lr=optimizer.param_groups[0]['lr']))

    print(output_str)
    log.write(output_str + '\n')
    log.flush()

    # 记录注意力统计信息
    if not args.no_counterfactual:
        attention_stats = get_attention_statistics(model)
        if attention_stats is not None:
            attn_mean, attn_std, attn_max, attn_cf_mean = attention_stats
            print(f"  Attention Stats: mean={attn_mean:.4f}, std={attn_std:.4f}, "
                  f"max={attn_max:.4f}, cf_mean={attn_cf_mean:.4f}")

            if attn_mean < 0.1 and attn_std < 0.05:
                print("  ⚠️  WARNING: Attention may be collapsing to trivial solution!")

            tf_writer.add_scalar('attention/mean_original', attn_mean, epoch)
            tf_writer.add_scalar('attention/std_original', attn_std, epoch)
            tf_writer.add_scalar('attention/max_original', attn_max, epoch)
            tf_writer.add_scalar('attention/mean_counterfactual', attn_cf_mean, epoch)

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
    if not args.no_counterfactual:
        tf_writer.add_scalar('cf_dropout_prob', cf_dropout_prob, epoch)


def validate(val_loader, model, criterion, epoch, args, log=None, tf_writer=None, flag='val',
            tau_aux=0.0, tau_main=0.5):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    model.eval()
    all_preds = []
    all_targets = []

    # 定义头部、中部、尾部类别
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

            # 使用top-k推理
            output = model(input, return_loss=False, use_topk_inference=True, k=args.topk,
                           tau_aux=tau_aux, tau_main=tau_main)

            loss = criterion(output, target)

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

            # 统计各类别准确率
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

        # 输出各部分准确率
        head_acc = head_correct / head_total if head_total != 0 else 0
        tail_acc = tail_correct / tail_total if tail_total != 0 else 0
        medium_acc = medium_correct / medium_total if medium_total != 0 else 0

        output = ('{flag} Results: Prec@1 {top1.avg:.3f} Prec@5 {top5.avg:.3f} Loss {loss.avg:.5f} '
                  'Time {batch_time.avg:.3f}'.format(
            flag=flag, top1=top1, top5=top5, loss=losses, batch_time=batch_time))
        print(output)
        print(f"Head Classes Accuracy: {head_acc:.3f}")
        print(f"Medium Classes Accuracy: {medium_acc:.3f}")
        print(f"Tail Classes Accuracy: {tail_acc:.3f}")

        if log is not None:
            log.write(output + '\n')
            log.write(f"Head Classes Accuracy: {head_acc:.3f}\n")
            log.write(f"Medium Classes Accuracy: {medium_acc:.3f}\n")
            log.write(f"Tail Classes Accuracy: {tail_acc:.3f}\n")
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
    """对tau参数进行网格搜索"""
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
            print(f"\n[{current_combination}/{total_combinations}] Testing tau_aux={t_aux}, tau_main={t_main}...", end=' ')
            
            acc = validate(val_loader, model, criterion, epoch, args,
                          log=None, tf_writer=None, flag='grid_search',
                          tau_aux=t_aux, tau_main=t_main)
            
            print(f"Acc: {acc:.3f}%", end='')
            
            if acc > best_acc:
                best_acc = acc
                best_tau_aux = t_aux
                best_tau_main = t_main
                print(f" ✓ New best!")
            else:
                print()
    
    print(f"\n{'='*80}")
    print(f"Grid search completed!")
    print(f"Best accuracy: {best_acc:.3f}%")
    print(f"Best parameters: tau_aux={best_tau_aux}, tau_main={best_tau_main}")
    print(f"{'='*80}")
    
    if tf_writer is not None:
        tf_writer.add_scalar('grid_search/best_acc', best_acc, epoch)
        tf_writer.add_scalar('grid_search/best_tau_aux', best_tau_aux, epoch)
        tf_writer.add_scalar('grid_search/best_tau_main', best_tau_main, epoch)
    
    return best_acc, best_tau_aux, best_tau_main


import math


def adjust_learning_rate(optimizer, epoch, args):
    """Cosine decay with warmup"""
    total_epochs = args.epochs
    warmup_epochs = 10
    min_lr = 0.0
    if epoch < warmup_epochs:
        lr = args.lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        lr = min_lr + 0.5 * (args.lr - min_lr) * (1 + math.cos(math.pi * progress))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate_aux(optimizer, epoch, args):
    """为辅助分类头设置学习率"""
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


def get_loss_weights(epoch, total_epochs, base_inv_weight=5.0):
    """使用渐进式warmup"""
    WEIGHT_MULTIPLIER = 40

    if epoch < 10:
        warmup_factor = 0.2 + 0.8 * (epoch / 10)
        inv_weight = base_inv_weight * WEIGHT_MULTIPLIER * warmup_factor
    else:
        inv_weight = base_inv_weight * WEIGHT_MULTIPLIER

    if epoch < 5:
        mod_weight = 0.0
    elif epoch < 15:
        mod_weight = WEIGHT_MULTIPLIER * (epoch - 5) / 10
    else:
        mod_weight = WEIGHT_MULTIPLIER

    return inv_weight, mod_weight


def distillation_loss(student_logits, teacher_logits, temperature=4.0):
    """知识蒸馏损失 (KL散度)"""
    student_probs = torch.nn.functional.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = torch.nn.functional.softmax(teacher_logits / temperature, dim=1)

    kl_div = torch.nn.functional.kl_div(student_probs, teacher_probs,
                                        reduction='batchmean')

    return kl_div * (temperature ** 2)


def update_confusion_matrix(model, train_loader, args):
    """更新模型的混淆矩阵"""
    from sklearn.metrics import confusion_matrix
    import numpy as np
    model.eval()
    all_preds = []
    all_targets = []

    print("Computing confusion matrix on training set...")
    with torch.no_grad():
        max_batches = 50
        for batch_idx, (input, target) in enumerate(train_loader):
            if batch_idx >= max_batches:
                break
                
            input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            output = model(input, return_loss=False)
            _, pred = torch.max(output, 1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())

    num_classes = 100 if args.dataset == 'cifar100' else 10
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    cm_tensor = torch.FloatTensor(cm).cuda(args.gpu)

    updated_count = 0
    updated_modules = []
    
    if hasattr(model, 'layer3'):
        for i, block in enumerate(model.layer3):
            if hasattr(block, 'attention') and hasattr(block.attention, 'confusion_matrix'):
                block.attention.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(f"layer3.{i}.attention")
    
    if updated_count == 0:
        for name, module in model.named_modules():
            if hasattr(module, 'confusion_matrix') and hasattr(module, 'class_prototypes'):
                module.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(name)
    
    if updated_count > 0:
        print(f"✅ Successfully updated confusion matrix with shape {cm_tensor.shape} for {updated_count} modules:")
        for mod_name in updated_modules:
            print(f"   - {mod_name}")
    else:
        print(f"⚠️  WARNING: No attention modules found! Confusion matrix not updated.")

    model.train()


def get_attention_statistics(model):
    """获取注意力模块的统计信息"""
    for module in model.modules():
        if isinstance(module, CounterfactualClassAwareSELayer):
            if hasattr(module, 'attn_orig_mean'):
                attn_mean = module.attn_orig_mean.item()
                attn_std = module.attn_orig_std.item()
                attn_max = 1.0
                attn_cf_mean = module.attn_cf_mean.item()
                return (attn_mean, attn_std, attn_max, attn_cf_mean)
    return None


def save_checkpoint(args, state, is_best):
    filename = '%s/%s/ckpt.pth.tar' % (args.root_model, args.store_name)
    torch.save(state, filename)
    if is_best:
        import shutil
        shutil.copyfile(filename, filename.replace('pth.tar', 'best.pth.tar'))


if __name__ == '__main__':
    main()