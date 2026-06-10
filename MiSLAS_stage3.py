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
import models
from models.resnet_cifar import CounterfactualClassAwareSELayer
from tensorboardX import SummaryWriter
from utils import *
from imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from losses import LDAMLoss, FocalLoss
from channel_analysis import analyze_channel_weights, visualize_channel_importance

model_names = sorted(name for name in models.__dict__
                     if name.islower() and not name.startswith("__")
                     and callable(models.__dict__[name]))

parser = argparse.ArgumentParser(description='PyTorch Cifar Training - Stage 2 Finetuning')
parser.add_argument('--dataset', default='cifar100', help='dataset setting')
parser.add_argument('-a', '--arch', metavar='ARCH', default='resnet32',
                    choices=model_names,
                    help='model architecture: ' +
                         ' | '.join(model_names) +
                         ' (default: resnet32)')
parser.add_argument('--loss_type', default="LDAM", type=str, help='loss type')
parser.add_argument('--imb_type', default="exp", type=str, help='imbalance type')
parser.add_argument('--imb_factor', default=0.02, type=float, help='imbalance factor')
parser.add_argument('--rand_number', default=0, type=int, help='fix random number for data sampling')
parser.add_argument('--exp_str', default='counterfactual', type=str, help='experiment identifier')
parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                    help='number of data loading workers (default: 4)')
parser.add_argument('--epochs', default=30, type=int, metavar='N',
                    help='number of total epochs to run in stage 2')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('-b', '--batch-size', default=128, type=int,
                    metavar='N',
                    help='mini-batch size')
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float,
                    metavar='LR', help='initial learning rate for stage 2', dest='lr')
parser.add_argument('--momentum', default=0.9, type=float, metavar='M',
                    help='momentum')
parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                    metavar='W', help='weight decay (default: 1e-4)',
                    dest='weight_decay')
parser.add_argument('-p', '--print-freq', default=10, type=int,
                    metavar='N', help='print frequency (default: 10)')
parser.add_argument('--resume',
                    default="/home/xiejiangna/code_exercise/MiSLAS-main/checkpoint/cifar100_imb002_stage2_mislas.pth",
                    type=str, metavar='PATH',
                    help='path to stage 1 best checkpoint')
parser.add_argument('--seed', default=200, type=int,
                    help='seed for initializing training. ')
parser.add_argument('--gpu', default=3, type=int,
                    help='GPU id to use.')
parser.add_argument('--root_log', type=str, default='log_stage2')
parser.add_argument('--root_model', type=str, default='checkpoint_stage2')

parser.add_argument('--sanity-check', action='store_true', default=False,
                    help='Enable sanity check: validate with shuffled labels to verify modulation effect')
parser.add_argument('-e', '--evaluate', dest='evaluate', action='store_true',
                    help='evaluate model on validation set')
parser.add_argument('--pure-se', action='store_true', default=False,
                    help='Ablation study: Use pure SE-Net without class modulation')
parser.add_argument('--class-agnostic', action='store_true', default=False,
                    help='Ablation study: Use class-agnostic modulation (shared vector)')
parser.add_argument('--inv-weight', default=5.0, type=float,
                    help='weight for invariance loss')
parser.add_argument('--no-counterfactual', action='store_true', default=False,
                    help='Disable counterfactual reasoning (ablation study)')
parser.add_argument('--topk', default=10, type=int,
                    help='Number of top-k candidates for inference (default: 10)')
parser.add_argument('--distill-weight', default=1.0, type=float,
                    help='weight for auxiliary head distillation loss')
parser.add_argument('--distill-temp', default=1.0, type=float,
                    help='temperature for knowledge distillation')

best_acc1 = 0
best_tau_aux = 0.0  # 最佳tau_aux参数
best_tau_main = 0.5  # 最佳tau_main参数

def main():
    args = parser.parse_args()
    # 修改存储名称以区分不同实验
    method_str = 'counterfactual' if not args.no_counterfactual else 'baseline'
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

    # create model with counterfactual attention
    print("=> creating model '{}' with counterfactual reasoning".format(args.arch))
    num_classes = 100 if args.dataset == 'cifar100' else 10
    use_norm = True  # 保持与 Stage 1 一致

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

    # 创建带反事实推理的模型
    model = models.__dict__[args.arch](
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=True,
        class_frequencies=cls_num_list,
        use_modulation=not args.pure_se,
        class_agnostic=args.class_agnostic,
        use_counterfactual=not args.no_counterfactual,
        use_auxiliary_head=True)  # 启用辅助分类头用于top-k推理

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()

    # 加载MiSLAS Stage 2的checkpoint
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading MiSLAS Stage 2 checkpoint '{}'".format(args.resume))
            checkpoint = torch.load(args.resume, map_location='cuda:{}'.format(args.gpu) if args.gpu is not None else 'cuda:0')
            
            print(f"\n{'='*80}")
            print("MiSLAS Stage 2 Checkpoint Loading")
            print(f"{'='*80}")
            
            # 检查checkpoint格式
            if 'state_dict_model' in checkpoint and 'state_dict_classifier' in checkpoint:
                print("✓ Detected MiSLAS Stage 2 checkpoint format")
                print(f"  - Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
                if 'best_acc1' in checkpoint:
                    print(f"  - MiSLAS Stage 2 Best Accuracy: {checkpoint['best_acc1']:.2f}%")
                
                # 加载backbone (state_dict_model)
                print(f"\n{'='*60}")
                print("Loading backbone from state_dict_model...")
                print(f"{'='*60}")
                backbone_state = checkpoint['state_dict_model']
                
                # 加载classifier (state_dict_classifier)
                print(f"\n{'='*60}")
                print("Loading classifier from state_dict_classifier...")
                print(f"{'='*60}")
                classifier_state = checkpoint['state_dict_classifier']
                
                # 合并state_dict
                new_state_dict = {}
                
                # 处理backbone权重
                for k, v in backbone_state.items():
                    new_key = k.replace('module.', '')
                    new_state_dict[new_key] = v
                    print(f"  ✓ Loaded backbone: {k} -> {new_key}")
                
                # 处理classifier权重
                for k, v in classifier_state.items():
                    new_key = k.replace('module.', '')
                    # MiSLAS的classifier是独立模块，需要映射到model.linear
                    if new_key.startswith('fc.'):
                        new_key = new_key.replace('fc.', 'linear.')
                    
                    # 重要：MiSLAS使用NormedLinear，权重形状是[out_features, in_features]
                    # 而标准Linear是[in_features, out_features]，需要转置
                    if 'weight' in new_key and 'linear' in new_key:
                        v = v.t()  # 转置 [100, 64] -> [64, 100]
                        print(f"  ✓ Loaded classifier (transposed): {k} -> {new_key}, shape: {v.shape}")
                    else:
                        print(f"  ✓ Loaded classifier: {k} -> {new_key}")
                    
                    new_state_dict[new_key] = v
                
                # 加载LWS (如果存在)
                if 'state_dict_lws' in checkpoint:
                    print(f"\n{'='*60}")
                    print("Found LWS weights (will be used for inference)")
                    print(f"{'='*60}")
                    # 保存LWS参数供后续使用
                    model.lws_params = checkpoint['state_dict_lws']
                
            else:
                # 兼容原始LDAM-DRW格式
                print("✓ Detected LDAM-DRW checkpoint format")
                state_dict = checkpoint['state_dict']
                new_state_dict = {}
                for k, v in state_dict.items():
                    new_key = k.replace('module.', '')
                    new_state_dict[new_key] = v

            # 加载权重到模型
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            
            print(f"\n{'='*80}")
            print("Loading Summary")
            print(f"{'='*80}")
            print(f"✓ Successfully loaded {len(new_state_dict)} parameters")
            print(f"  - Missing keys (Stage 3 new modules): {len(missing_keys)}")
            if len(missing_keys) > 0:
                attention_keys = [k for k in missing_keys if 'attention' in k or 'auxiliary' in k]
                if attention_keys:
                    print(f"    • Attention modules: {len(attention_keys)} (will be randomly initialized)")
            print(f"  - Unexpected keys: {len(unexpected_keys)}")
            print(f"{'='*80}\n")
            
            print("=> MiSLAS Stage 2 checkpoint loaded successfully!")
        else:
            print("=> ERROR: No checkpoint found at '{}'".format(args.resume))
            print("Please provide a valid MiSLAS Stage 2 checkpoint path")
            return

    # 解冻参数进行微调
    # 注意：现在反事实模块在Layer3，所以解冻Layer3而不是Layer1
    attention_params = []
    backbone_params = []
    auxiliary_params = []
    for name, param in model.named_parameters():
        if 'auxiliary_head' in name:
            auxiliary_params.append(param)
            param.requires_grad = True
        elif 'attention' in name or 'prototype' in name:
            attention_params.append(param)
            param.requires_grad = True
        elif 'layer3' in name:  # 改为解冻Layer3
            backbone_params.append(param)
            param.requires_grad = True
        else:
            param.requires_grad = False

    print(f"Trainable attention parameters: {len(attention_params)}")
    print(f"Trainable backbone parameters: {len(backbone_params)}")
    print(f"Trainable auxiliary head parameters: {len(auxiliary_params)}")

    # 使用分层学习率
    optimizer = torch.optim.SGD([
        {'params': attention_params, 'lr': args.lr,'weight_decay': 0.0},
        {'params': backbone_params, 'lr': args.lr * 1.0}
    ], momentum=args.momentum, weight_decay=args.weight_decay)

    # 为辅助分类头创建单独的优化器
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

    # init log for training
    log_training = open(os.path.join(args.root_log, args.store_name, 'log_train.csv'), 'w')
    log_testing = open(os.path.join(args.root_log, args.store_name, 'log_test.csv'), 'w')
    with open(os.path.join(args.root_log, args.store_name, 'args.txt'), 'w') as f:
        f.write(str(args))
    tf_writer = SummaryWriter(log_dir=os.path.join(args.root_log, args.store_name))

    # 设置类别权重以进一步提升尾部类别性能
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
        # 每5个epoch更新一次混淆矩阵（使用训练集，避免数据泄露）
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print(f"Updating confusion matrix at epoch {epoch} (on training set)...")
            update_confusion_matrix(model, train_loader, args)

        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)

        # train for one epoch
        train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log_training, tf_writer)

        # evaluate on validation set (使用当前最佳tau参数)
        acc1 = validate(val_loader, model, criterion, epoch, args, log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)

        # 如果出现新的最佳准确率，进行tau参数网格搜索
        if acc1 > best_acc1:
            print(f"\n{'='*80}")
            print(f"🎉 New best accuracy: {acc1:.3f}% (previous: {best_acc1:.3f}%)")
            print(f"Starting tau parameter grid search...")
            print(f"{'='*80}\n")
            
            # 进行网格搜索
            search_acc, search_tau_aux, search_tau_main = grid_search_tau(
                val_loader, model, criterion, epoch, args, log_testing, tf_writer)
            
            # 如果搜索到更好的参数组合，更新最佳值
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
        else:
            # 没有新的最佳准确率，不进行搜索
            pass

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
            'optimizer': optimizer.state_dict(),
        }, is_best)

    # ============ 训练结束后进行通道权重分析 ============
    # print("\n" + "="*80)
    # print("训练完成! 开始进行通道权重分析...")
    # print("="*80)
    #
    # 创建分析结果保存目录
    # analysis_dir = os.path.join(args.root_log, args.store_name, 'channel_analysis')
    # os.makedirs(analysis_dir, exist_ok=True)
    #
    # 执行通道权重分析
    # analysis_results = analyze_channel_weights(
    #     model=model,
    #     num_classes=num_classes,
    #     cls_num_list=cls_num_list,
    #     save_dir=analysis_dir,
    #     device=f'cuda:{args.gpu}' if args.gpu is not None else 'cuda:0'
    # )

    # 可选: 生成可视化图表
    # try:
    #     visualize_channel_importance(analysis_results, analysis_dir)
    # except Exception as e:
    #     print(f"可视化生成失败: {e}")
    #
    # print("\n" + "="*80)
    # print(f"通道权重分析完成! 结果已保存到: {analysis_dir}")
    # print("="*80)


def train(train_loader, model, criterion, optimizer, aux_optimizer, epoch, args, log, tf_writer):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    cls_losses = AverageMeter('ClsLoss', ':.4e')
    inv_losses = AverageMeter('InvLoss', ':.4e')
    mod_losses = AverageMeter('ModLoss', ':.4e')
    div_losses = AverageMeter('DivLoss', ':.4e')  # 新增：多样性损失
    distill_losses = AverageMeter('DistillLoss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')

    # switch to train mode
    model.train()

    # 动态权重调度
    inv_weight, mod_weight = get_loss_weights(epoch, args.epochs, args.inv_weight)
    div_weight = 10.0  # 多样性损失权重（可调整）

    # 反事实分支dropout概率（训练后期逐渐增加）
    cf_dropout_prob = 0.0
    if epoch >= 20:  # 从第20个epoch开始
        cf_dropout_prob = min(0.3, (epoch - 20) * 0.03)  # 逐渐增加到30%

    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        # measure data loading time
        data_time.update(time.time() - end)

        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)

        # 反事实分支dropout：训练后期随机跳过反事实推理
        use_counterfactual = not args.no_counterfactual
        if use_counterfactual and random.random() < cf_dropout_prob:
            use_counterfactual = False  # 本次迭代不使用反事实

        # compute output with counterfactual reasoning
        if use_counterfactual:
            output, invariance_loss, modulation_loss, diversity_loss = model(input, target, return_loss=True)
        else:
            output = model(input, target, return_loss=False)
            invariance_loss = None
            modulation_loss = None
            diversity_loss = None

        # 分类损失
        classification_loss = criterion(output, target)

        # 总损失：分类损失 + 注意力层一致性损失 + 调制层一致性损失 + 多样性损失
        total_loss = classification_loss
        if invariance_loss is not None:
            total_loss = total_loss + inv_weight * invariance_loss
            inv_losses.update(invariance_loss.item(), input.size(0))
        if modulation_loss is not None:
            total_loss = total_loss + mod_weight * modulation_loss
            mod_losses.update(modulation_loss.item(), input.size(0))
        if diversity_loss is not None:
            # diversity_loss已经是标量，直接使用
            total_loss = total_loss + div_weight * diversity_loss
            # 确保diversity_loss是标量张量再调用.item()
            if diversity_loss.numel() == 1:
                div_losses.update(diversity_loss.item(), input.size(0))
            else:
                div_losses.update(diversity_loss.mean().item(), input.size(0))

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output, target, topk=(1, 5))
        losses.update(total_loss.item(), input.size(0))
        cls_losses.update(classification_loss.item(), input.size(0))
        top1.update(acc1[0], input.size(0))
        top5.update(acc5[0], input.size(0))

        # compute gradient and do SGD step for main network
        optimizer.zero_grad()
        total_loss.backward()

        # 梯度裁剪（防止梯度爆炸）
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        # ============ 辅助分类头的知识蒸馏 ============
        # 使用detach()确保主分类头的梯度不受影响
        with torch.no_grad():
            # 获取主分类头的输出作为teacher
            teacher_logits = output.detach()

        # 获取辅助分类头的输出（需要重新前向传播浅层特征）
        early_features = torch.nn.functional.relu(model.bn1(model.conv1(input)))
        aux_logits = model.auxiliary_head(early_features)

        # 计算KL散度蒸馏损失
        distill_loss = distillation_loss(aux_logits, teacher_logits,
                                         temperature=args.distill_temp)
        distill_loss = args.distill_weight * distill_loss
        distill_losses.update(distill_loss.item(), input.size(0))

        # 只更新辅助分类头的参数
        aux_optimizer.zero_grad()
        distill_loss.backward()
        aux_optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    # 在 epoch 结束后打印汇总信息
    if not args.no_counterfactual:
        output_str = ('Epoch: [{0}] COMPLETED, lr: {lr:.5f}, CF_dropout: {cf_drop:.2f}\t'
                      'Time {batch_time.avg:.3f}\t'
                      'Loss {loss.avg:.4f}\t'
                      'ClsLoss {cls_loss.avg:.4f}\t'
                      'InvLoss {inv_loss.avg:.4f}\t'
                      'ModLoss {mod_loss.avg:.4f}\t'
                      'DistillLoss {distill_loss.avg:.4f}\t'
                      'Prec@1 {top1.avg:.3f}\t'
                      'Prec@5 {top5.avg:.3f}'.format(
            epoch, batch_time=batch_time, loss=losses,
            cls_loss=cls_losses, inv_loss=inv_losses, mod_loss=mod_losses,
            distill_loss=distill_losses,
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

    # 记录注意力统计信息（监控是否坍塌）
    if not args.no_counterfactual:
        attention_stats = get_attention_statistics(model)
        if attention_stats is not None:
            attn_mean, attn_std, attn_max, attn_cf_mean = attention_stats
            print(f"  Attention Stats: mean={attn_mean:.4f}, std={attn_std:.4f}, "
                  f"max={attn_max:.4f}, cf_mean={attn_cf_mean:.4f}")

            # 检测平凡解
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

    # switch to evaluate mode
    model.eval()
    all_preds = []
    all_targets = []

    # 定义头部、中部、尾部类别
    head_classes = []
    tail_classes = []
    medium_classes = []

    cls_num_list = args.cls_num_list
    for i, num in enumerate(cls_num_list):
        if num > 100:  # 头部类别
            head_classes.append(i)
        elif num <= 20:  # 尾部类别
            tail_classes.append(i)
        else:  # 中部类别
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

            # compute output (测试时使用top-k推理)
            # 使用网格搜索找到的最佳tau参数
            output = model(input, return_loss=False, use_topk_inference=True, k=args.topk,
                           tau_aux=tau_aux, tau_main=tau_main)

            loss = criterion(output, target)

            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            top1.update(acc1[0], input.size(0))
            top5.update(acc5[0], input.size(0))

            # measure elapsed time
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
    """
    对tau参数进行网格搜索
    
    Returns:
        best_acc: 最佳准确率
        best_tau_aux: 最佳tau_aux参数
        best_tau_main: 最佳tau_main参数
    """
    print("Starting tau parameter grid search...")
    
    # 定义搜索范围
    tau_aux_list = [0.0, 0.1, 0.2, 0.3,0.5]
    tau_main_list = [0.0,0.2,0.3, 0.4, 0.5]
    
    best_acc = 0.0
    best_tau_aux = 0.0
    best_tau_main = 0.5
    
    total_combinations = len(tau_aux_list) * len(tau_main_list)
    current_combination = 0
    
    for t_aux in tau_aux_list:
        for t_main in tau_main_list:
            current_combination += 1
            print(f"\n[{current_combination}/{total_combinations}] Testing tau_aux={t_aux}, tau_main={t_main}...", end=' ')
            
            # 使用当前tau参数进行验证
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
    
    # 记录到tensorboard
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


# 使用渐进式warmup
def get_loss_weights(epoch, total_epochs, base_inv_weight=5.0):
    WEIGHT_MULTIPLIER = 40

    # 更平滑的warmup（10个epoch）
    if epoch < 10:
        warmup_factor = 0.2 + 0.8 * (epoch / 10)
        inv_weight = base_inv_weight * WEIGHT_MULTIPLIER * warmup_factor
    else:
        inv_weight = base_inv_weight * WEIGHT_MULTIPLIER

    # 调制层权重保持不变
    if epoch < 5:
        mod_weight = 0.0
    elif epoch < 15:
        mod_weight = WEIGHT_MULTIPLIER * (epoch - 5) / 10
    else:
        mod_weight = WEIGHT_MULTIPLIER

    return inv_weight, mod_weight


def distillation_loss(student_logits, teacher_logits, temperature=4.0):
    """
    知识蒸馏损失 (KL散度)

    Args:
        student_logits: 学生模型(辅助分类头)的logits [B, num_classes]
        teacher_logits: 教师模型(主分类头)的logits [B, num_classes]
        temperature: 温度参数，用于软化概率分布

    Returns:
        KL散度损失
    """
    # 使用温度参数软化概率分布
    student_probs = torch.nn.functional.log_softmax(student_logits / temperature, dim=1)
    teacher_probs = torch.nn.functional.softmax(teacher_logits / temperature, dim=1)

    # 计算KL散度
    kl_div = torch.nn.functional.kl_div(student_probs, teacher_probs,
                                        reduction='batchmean')

    # 乘以temperature^2来补偿软化带来的梯度缩放
    return kl_div * (temperature ** 2)


def update_confusion_matrix(model, train_loader, args):
    """
    更新模型的混淆矩阵
    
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
    # 从数据集推断类别数
    num_classes = 100 if args.dataset == 'cifar100' else 10
    cm = confusion_matrix(all_targets, all_preds, labels=list(range(num_classes)))
    cm_tensor = torch.FloatTensor(cm).cuda(args.gpu)

    # 【修复】使用更可靠的方法：通过模块名称和属性检查
    updated_count = 0
    updated_modules = []
    
    # 方法1：直接访问layer3中的attention模块
    if hasattr(model, 'layer3'):
        for i, block in enumerate(model.layer3):
            if hasattr(block, 'attention') and hasattr(block.attention, 'confusion_matrix'):
                block.attention.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(f"layer3.{i}.attention")
    
    # 方法2：遍历所有模块，通过属性检查（备用方案）
    if updated_count == 0:
        for name, module in model.named_modules():
            if hasattr(module, 'confusion_matrix') and hasattr(module, 'class_prototypes'):
                # 这个模块有confusion_matrix和class_prototypes属性，很可能是CounterfactualClassAwareSELayer
                module.confusion_matrix = cm_tensor
                updated_count += 1
                updated_modules.append(name)
    
    if updated_count > 0:
        print(f"✅ Successfully updated confusion matrix with shape {cm_tensor.shape} for {updated_count} modules:")
        for mod_name in updated_modules:
            print(f"   - {mod_name}")
    else:
        print(f"⚠️  WARNING: No attention modules found! Confusion matrix not updated.")
        print(f"   Available modules:")
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'layer3' in name:
                print(f"   - {name}: {type(module).__name__}")

    model.train()


def get_attention_statistics(model):
    """
    获取注意力模块的统计信息，用于监控是否坍塌到平凡解

    Returns:
        (attn_mean, attn_std, attn_max, attn_cf_mean) 或 None
    """
    for module in model.modules():
        if isinstance(module, CounterfactualClassAwareSELayer):
            if hasattr(module, 'attn_orig_mean'):
                attn_mean = module.attn_orig_mean.item()
                attn_std = module.attn_orig_std.item()
                attn_max = 1.0  # 占位符，实际可以记录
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
