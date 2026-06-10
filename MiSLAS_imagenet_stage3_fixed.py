"""
MiSLAS + CAM Stage 3 Training for ImageNet-LT
三模块架构: ResNet_FE_CAM + Classifier + LWS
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
from tensorboardX import SummaryWriter
from sklearn.metrics import confusion_matrix as sklearn_confusion_matrix

from imagenet_lt_dataset import ImageNetLTDataset, ImageNetLTDatasetEval
from models.resnet_imagenet_cam import (
    resnet50_fe_cam, 
    Classifier, 
    LearnableWeightScaling,
    CounterfactualClassAwareSELayer
)


def parse_args():
    parser = argparse.ArgumentParser(description='MiSLAS+CAM Stage 3 Training for ImageNet-LT')
    parser.add_argument('--data', default='/home/xiejiangna/code_exercise/Balanced-Contrastive-Learning-main/data_imagenet/imageNet1K/',
                        type=str, help='path to ImageNet-LT dataset')
    parser.add_argument('--train-txt', default='./data_txt/ImageNet_LT_train.txt',
                        type=str, help='path to train txt file')
    parser.add_argument('--val-txt', default='./data_txt/ImageNet_LT_test.txt',
                        type=str, help='path to val txt file')
    parser.add_argument('--resume', default="/home/xiejiangna/code_exercise/MiSLAS-main/imagenet_resnet50_stage2_mislas.pth.tar",
                        type=str, metavar='PATH',
                        help='path to MiSLAS stage 2 checkpoint')
    parser.add_argument('-j', '--workers', default=8, type=int,
                        help='number of data loading workers')
    parser.add_argument('--epochs', default=30, type=int,
                        help='number of total epochs to run in stage 3')
    parser.add_argument('--start-epoch', default=0, type=int,
                        help='manual epoch number')
    parser.add_argument('-b', '--batch-size', default=64, type=int,
                        help='mini-batch size')
    parser.add_argument('--lr', '--learning-rate', default=0.0001, type=float,
                        help='initial learning rate for stage 3', dest='lr')
    parser.add_argument('--momentum', default=0.9, type=float,
                        help='momentum')
    parser.add_argument('--wd', '--weight-decay', default=5e-4, type=float,
                        help='weight decay', dest='weight_decay')
    parser.add_argument('-p', '--print-freq', default=100, type=int,
                        help='print frequency')
    parser.add_argument('--seed', default=None, type=int,
                        help='seed for initializing training')
    parser.add_argument('--gpu', default=0, type=int,
                        help='GPU id to use')
    parser.add_argument('--root-log', type=str, default='log_imagenet_stage3')
    parser.add_argument('--root-model', type=str, default='checkpoint_imagenet_stage3')
    parser.add_argument('--exp-str', default='mislas_cam', type=str,
                        help='experiment identifier')
    
    # CAM相关参数
    parser.add_argument('--pure-se', action='store_true', default=False,
                        help='Use pure SE-Net without class modulation')
    parser.add_argument('--class-agnostic', action='store_true', default=False,
                        help='Use class-agnostic modulation')
    parser.add_argument('--inv-weight', default=5.0, type=float,
                        help='weight for invariance loss')
    parser.add_argument('--no-counterfactual', action='store_true', default=False,
                        help='Disable counterfactual reasoning')
    parser.add_argument('--topk', default=10, type=int,
                        help='Number of top-k candidates for inference')
    parser.add_argument('--distill-weight', default=0.1, type=float,
                        help='weight for auxiliary head distillation loss')
    parser.add_argument('--distill-temp', default=1.0, type=float,
                        help='temperature for knowledge distillation')
    
    args = parser.parse_args()
    return args


best_acc1 = 0
best_tau_aux = 0.0
best_tau_main = 0.5


def main():
    args = parse_args()
    
    # 创建存储目录
    method_str = 'counterfactual' if not args.no_counterfactual else 'baseline'
    if args.pure_se:
        method_str += '_pure_se'
    if args.class_agnostic:
        method_str += '_agnostic'
    
    args.store_name = f'imagenet_lt_mislas_{method_str}_{args.exp_str}'
    
    os.makedirs(os.path.join(args.root_log, args.store_name), exist_ok=True)
    os.makedirs(os.path.join(args.root_model, args.store_name), exist_ok=True)
    
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        warnings.warn('You have chosen to seed training.')
    
    if args.gpu is not None:
        warnings.warn('You have chosen a specific GPU.')
    
    main_worker(args)


def main_worker(args):
    global best_acc1, best_tau_aux, best_tau_main
    
    if args.gpu is not None:
        print(f"Use GPU: {args.gpu} for training")
    
    # 加载数据集获取类别频率
    print("=> Loading dataset to get class frequencies...")
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0),
        transforms.ToTensor(),
        normalize,
    ])
    
    transform_val = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    train_dataset = ImageNetLTDataset(args.data, args.train_txt, transform=transform_train)
    val_dataset = ImageNetLTDatasetEval(args.data, args.val_txt, 
                                        class_map=train_dataset.class_map,
                                        transform=transform_val)
    
    cls_num_list = train_dataset.get_cls_num_list()
    args.cls_num_list = cls_num_list
    
    print(f"=> Dataset loaded. Total classes: {len(cls_num_list)}")
    print(f"=> Head class samples: {cls_num_list[0]}, Tail class samples: {cls_num_list[-1]}")
    
    # ============ 创建三个独立模块 ============
    print("\n" + "="*80)
    print("Creating Three-Module Architecture (MiSLAS Compatible)")
    print("="*80)
    
    # 1. 特征提取器 + CAM
    print("1. Creating ResNet50_FE_CAM (Feature Extractor + CAM)...")
    model = resnet50_fe_cam(
        pretrained=False,
        num_classes=1000,
        use_class_attention=True,
        class_frequencies=cls_num_list,
        use_modulation=not args.pure_se,
        class_agnostic=args.class_agnostic,
        use_counterfactual=not args.no_counterfactual,
        use_auxiliary_head=True
    )
    
    # 2. 分类器
    print("2. Creating Classifier (Linear)...")
    classifier = Classifier(feat_in=2048, num_classes=1000)
    
    # 3. LWS
    print("3. Creating LearnableWeightScaling (LWS)...")
    lws_model = LearnableWeightScaling(num_classes=1000)
    
    print("="*80 + "\n")
    
    # 移动到GPU
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        model = model.cuda(args.gpu)
        classifier = classifier.cuda(args.gpu)
        lws_model = lws_model.cuda(args.gpu)
    else:
        model = torch.nn.DataParallel(model).cuda()
        classifier = torch.nn.DataParallel(classifier).cuda()
        lws_model = torch.nn.DataParallel(lws_model).cuda()
    
    # ============ 加载MiSLAS Stage 2的checkpoint ============
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\n{'='*80}")
            print(f"Loading MiSLAS Stage 2 Checkpoint")
            print(f"{'='*80}")
            print(f"Checkpoint path: {args.resume}")
            
            checkpoint = torch.load(args.resume, 
                                   map_location=f'cuda:{args.gpu}' if args.gpu is not None else 'cuda:0',
                                   weights_only=False)
            
            # 检查checkpoint格式
            if 'state_dict_model' in checkpoint and 'state_dict_classifier' in checkpoint:
                print("✓ Detected MiSLAS Stage 2 checkpoint format")
                print(f"  - Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
                if 'best_acc1' in checkpoint:
                    print(f"  - MiSLAS Stage 2 Best Accuracy: {checkpoint['best_acc1']:.2f}%")
                
                # 加载backbone (ResNet_FE)
                print(f"\n{'='*60}")
                print("Loading backbone (state_dict_model)...")
                print(f"{'='*60}")
                backbone_state = checkpoint['state_dict_model']
                new_backbone_state = {}
                for k, v in backbone_state.items():
                    new_key = k.replace('module.', '')
                    new_backbone_state[new_key] = v
                
                missing_keys, unexpected_keys = model.load_state_dict(new_backbone_state, strict=False)
                print(f"✓ Loaded {len(new_backbone_state)} backbone parameters")
                print(f"  - Missing keys (CAM modules): {len(missing_keys)}")
                print(f"  - Unexpected keys: {len(unexpected_keys)}")
                
                # 加载classifier
                print(f"\n{'='*60}")
                print("Loading classifier (state_dict_classifier)...")
                print(f"{'='*60}")
                classifier_state = checkpoint['state_dict_classifier']
                new_classifier_state = {}
                for k, v in classifier_state.items():
                    new_key = k.replace('module.', '')
                    new_classifier_state[new_key] = v
                
                classifier.load_state_dict(new_classifier_state, strict=True)
                print(f"✓ Loaded {len(new_classifier_state)} classifier parameters")
                
                # 加载LWS (关键!)
                if 'state_dict_lws' in checkpoint:
                    print(f"\n{'='*60}")
                    print("Loading LWS (state_dict_lws) - CRITICAL COMPONENT!")
                    print(f"{'='*60}")
                    lws_state = checkpoint['state_dict_lws']
                    new_lws_state = {}
                    for k, v in lws_state.items():
                        new_key = k.replace('module.', '')
                        new_lws_state[new_key] = v
                    
                    lws_model.load_state_dict(new_lws_state, strict=True)
                    print(f"✓ Loaded {len(new_lws_state)} LWS parameters")
                    print(f"  - LWS learned_norm shape: {lws_model.learned_norm.shape}")
                else:
                    print(f"\n{'='*60}")
                    print("⚠️  WARNING: No LWS weights found in checkpoint!")
                    print("LWS will be randomly initialized (may affect performance)")
                    print(f"{'='*60}")
                
                print(f"\n{'='*80}")
                print("✓ MiSLAS Stage 2 checkpoint loaded successfully!")
                print(f"{'='*80}\n")
            else:
                print("✗ ERROR: Checkpoint format not recognized")
                print("Expected keys: state_dict_model, state_dict_classifier, state_dict_lws")
                return
        else:
            print(f"✗ ERROR: No checkpoint found at '{args.resume}'")
            return
    else:
        print("✗ ERROR: No checkpoint specified. Please provide --resume path")
        return
    
    # ============ 设置可训练参数 ============
    print("\n" + "="*80)
    print("Setting Trainable Parameters")
    print("="*80)
    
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
        elif 'layer4' in name:  # 解冻Layer4
            backbone_params.append(param)
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    # 分类器和LWS也需要微调(使用更小的学习率)
    classifier_params = list(classifier.parameters())
    lws_params = list(lws_model.parameters())
    
    for param in classifier.parameters():
        param.requires_grad = True  # 允许微调
    for param in lws_model.parameters():
        param.requires_grad = True  # 允许微调
    
    print(f"✓ Trainable attention parameters: {len(attention_params)}")
    print(f"✓ Trainable backbone parameters: {len(backbone_params)}")
    print(f"✓ Trainable auxiliary head parameters: {len(auxiliary_params)}")
    print(f"✓ Trainable classifier parameters: {len(classifier_params)}")
    print(f"✓ Trainable LWS parameters: {len(lws_params)}")
    print("="*80 + "\n")
    
    # 使用分层学习率 - 分类器和LWS使用最小学习率
    optimizer = torch.optim.SGD([
        {'params': attention_params, 'lr': args.lr, 'weight_decay': 0.0},
        {'params': backbone_params, 'lr': args.lr * 1.0},
        {'params': classifier_params, 'lr': args.lr * 0.1},  # 分类器用小学习率
        {'params': lws_params, 'lr': args.lr * 0.1}  # LWS用小学习率
    ], momentum=args.momentum, weight_decay=args.weight_decay)
    
    # 为辅助分类头创建单独的优化器
    aux_optimizer = torch.optim.SGD(auxiliary_params, lr=args.lr * 0.5,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)
    
    cudnn.benchmark = True
    
    # 数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True)
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=64, shuffle=False,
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
    
    criterion = nn.CrossEntropyLoss(weight=per_cls_weights).cuda(args.gpu)
    
    # 训练循环
    for epoch in range(args.start_epoch, args.epochs):
        # 每5个epoch更新一次混淆矩阵
        if epoch % 5 == 0 and epoch > 0 and not args.no_counterfactual:
            print(f"Updating confusion matrix at epoch {epoch}...")
            update_confusion_matrix(model, train_loader, args)
        
        adjust_learning_rate(optimizer, epoch, args)
        adjust_learning_rate_aux(aux_optimizer, epoch, args)
        
        # 训练一个epoch
        train(train_loader, model, classifier, lws_model, criterion, 
              optimizer, aux_optimizer, epoch, args, log_training, tf_writer)
        
        # 验证
        acc1 = validate(val_loader, model, classifier, lws_model, criterion, 
                       epoch, args, log_testing, tf_writer,
                       tau_aux=best_tau_aux, tau_main=best_tau_main)
        
        # 更新最佳准确率
        is_best = acc1 > best_acc1
        if is_best:
            best_acc1 = acc1
        
        tf_writer.add_scalar('acc/test_top1_best', best_acc1, epoch)
        
        output_best = f'Best Prec@1: {best_acc1:.3f}%\n'
        print(output_best)
        log_testing.write(output_best + '\n')
        log_testing.flush()
        
        # 保存checkpoint
        save_checkpoint(args, {
            'epoch': epoch + 1,
            'state_dict_model': model.state_dict(),
            'state_dict_classifier': classifier.state_dict(),
            'state_dict_lws': lws_model.state_dict(),
            'best_acc1': best_acc1,
            'optimizer': optimizer.state_dict(),
        }, is_best)


def train(train_loader, model, classifier, lws_model, criterion, 
          optimizer, aux_optimizer, epoch, args, log, tf_writer):
    """训练一个epoch"""
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    cls_losses = AverageMeter('ClsLoss', ':.4e')
    inv_losses = AverageMeter('InvLoss', ':.4e')
    mod_losses = AverageMeter('ModLoss', ':.4e')
    div_losses = AverageMeter('DivLoss', ':.4e')
    distill_losses = AverageMeter('DistillLoss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    
    # 切换到训练模式
    model.train()
    classifier.train()  # 分类器也训练
    lws_model.train()   # LWS也训练
    
    # 动态权重调度 (ImageNet专用: 更小的权重,因为有2个CAM模块)
    inv_weight, mod_weight = get_loss_weights(epoch, args.epochs, args.inv_weight)
    div_weight = 1.0  # ImageNet: 10.0 → 1.0 (降低10倍)
    
    end = time.time()
    for i, (input, target) in enumerate(train_loader):
        data_time.update(time.time() - end)
        
        if args.gpu is not None:
            input = input.cuda(args.gpu, non_blocking=True)
        target = target.cuda(args.gpu, non_blocking=True)
        
        # ============ 三模块前向传播 ============
        # 1. 特征提取 + CAM
        features, aux_logits, invariance_loss, modulation_loss, diversity_loss = model(
            input, target, return_loss=True)
        
        # 2. 分类器
        logits = classifier(features)
        
        # 3. LWS
        output = lws_model(logits)
        
        # 计算损失
        cls_loss = criterion(output, target)
        
        # 辅助分类头蒸馏损失
        if aux_logits is not None:
            distill_loss = nn.KLDivLoss(reduction='batchmean')(
                nn.functional.log_softmax(aux_logits / args.distill_temp, dim=1),
                nn.functional.softmax(output.detach() / args.distill_temp, dim=1)
            ) * (args.distill_temp ** 2)
            distill_loss = distill_loss * args.distill_weight
        else:
            distill_loss = torch.tensor(0.0).cuda(args.gpu)
        
        # 总损失
        loss = cls_loss + distill_loss
        if invariance_loss is not None:
            loss = loss + inv_weight * invariance_loss
        if modulation_loss is not None:
            loss = loss + mod_weight * modulation_loss
        if diversity_loss is not None:
            loss = loss + div_weight * diversity_loss
        
        # 计算准确率
        acc1 = accuracy(output, target, topk=(1,))[0]
        
        # 更新统计
        losses.update(loss.item(), input.size(0))
        cls_losses.update(cls_loss.item(), input.size(0))
        if invariance_loss is not None:
            inv_losses.update(invariance_loss.item(), input.size(0))
        if modulation_loss is not None:
            mod_losses.update(modulation_loss.item(), input.size(0))
        if diversity_loss is not None:
            div_losses.update(diversity_loss.item(), input.size(0))
        distill_losses.update(distill_loss.item(), input.size(0))
        top1.update(acc1.item(), input.size(0))
        
        # 反向传播
        optimizer.zero_grad()
        aux_optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪 (防止梯度爆炸)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=5.0)
        torch.nn.utils.clip_grad_norm_(lws_model.parameters(), max_norm=5.0)
        
        optimizer.step()
        aux_optimizer.step()
        
        batch_time.update(time.time() - end)
        end = time.time()
        
        if i % args.print_freq == 0:
            print(f'Epoch: [{epoch}][{i}/{len(train_loader)}]\t'
                  f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                  f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                  f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})')
    
    # 记录到tensorboard
    tf_writer.add_scalar('loss/train', losses.avg, epoch)
    tf_writer.add_scalar('loss/train_cls', cls_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_inv', inv_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_mod', mod_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_div', div_losses.avg, epoch)
    tf_writer.add_scalar('loss/train_distill', distill_losses.avg, epoch)
    tf_writer.add_scalar('acc/train_top1', top1.avg, epoch)
    
    print(f'Epoch: [{epoch}] COMPLETED, lr: {optimizer.param_groups[0]["lr"]:.5f}\t'
          f'Loss {losses.avg:.4f}\tClsLoss {cls_losses.avg:.4f}\t'
          f'InvLoss {inv_losses.avg:.4f}\tModLoss {mod_losses.avg:.4f}\t'
          f'DivLoss {div_losses.avg:.4f}\tDistillLoss {distill_losses.avg:.4f}\t'
          f'Acc@1 {top1.avg:.3f}')


def validate(val_loader, model, classifier, lws_model, criterion, epoch, args, 
             log, tf_writer, tau_aux=0.0, tau_main=0.5):
    """验证"""
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    
    # 切换到评估模式
    model.eval()
    classifier.eval()
    lws_model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        end = time.time()
        for i, (input, target) in enumerate(val_loader):
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            # ============ 三模块前向传播 ============
            # 1. 特征提取 (验证时不传入标签,避免数据泄露!)
            if model.use_auxiliary_head:
                features, aux_logits = model(input, None, return_loss=False)  # ✅ 不传标签
            else:
                features = model(input, None, return_loss=False)  # ✅ 不传标签
                aux_logits = None
            
            # 2. 分类器
            logits = classifier(features)
            
            # 3. LWS
            output = lws_model(logits)
            
            # Logits调整
            if tau_main > 0:
                prior = torch.tensor(args.cls_num_list, dtype=torch.float32).cuda(args.gpu)
                prior = prior / prior.sum()
                log_prior = torch.log(prior + 1e-8)
                output = output - tau_main * log_prior
            
            loss = criterion(output, target)
            
            # 计算准确率
            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            
            losses.update(loss.item(), input.size(0))
            top1.update(acc1.item(), input.size(0))
            top5.update(acc5.item(), input.size(0))
            
            # 收集预测结果
            _, pred = output.topk(1, 1, True, True)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(target.cpu().numpy())
            
            batch_time.update(time.time() - end)
            end = time.time()
            
            if i % args.print_freq == 0:
                print(f'Test: [{i}/{len(val_loader)}]\t'
                      f'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                      f'Acc@1 {top1.val:.3f} ({top1.avg:.3f})\t'
                      f'Acc@5 {top5.val:.3f} ({top5.avg:.3f})')
    
    # 计算各组准确率
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # 按类别频率分组
    many_shot = all_targets < 333  # 头部类别
    medium_shot = (all_targets >= 333) & (all_targets < 666)  # 中部类别
    few_shot = all_targets >= 666  # 尾部类别
    
    acc_many = (all_preds[many_shot] == all_targets[many_shot]).mean() if many_shot.sum() > 0 else 0
    acc_medium = (all_preds[medium_shot] == all_targets[medium_shot]).mean() if medium_shot.sum() > 0 else 0
    acc_few = (all_preds[few_shot] == all_targets[few_shot]).mean() if few_shot.sum() > 0 else 0
    
    print(f'val Results: Acc@1 {top1.avg:.3f} Acc@5 {top5.avg:.3f} Loss {losses.avg:.5f} Time {batch_time.avg:.3f}')
    print(f'Head Classes Accuracy: {acc_many:.3f}')
    print(f'Medium Classes Accuracy: {acc_medium:.3f}')
    print(f'Tail Classes Accuracy: {acc_few:.3f}')
    
    # 记录到tensorboard
    tf_writer.add_scalar('acc/test_top1', top1.avg, epoch)
    tf_writer.add_scalar('acc/test_top5', top5.avg, epoch)
    tf_writer.add_scalar('acc/test_many', acc_many * 100, epoch)
    tf_writer.add_scalar('acc/test_medium', acc_medium * 100, epoch)
    tf_writer.add_scalar('acc/test_few', acc_few * 100, epoch)
    tf_writer.add_scalar('loss/test', losses.avg, epoch)
    
    return top1.avg


def update_confusion_matrix(model, train_loader, args):
    """更新混淆矩阵"""
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for i, (input, target) in enumerate(train_loader):
            if i >= 100:  # 只使用部分数据更新混淆矩阵
                break
            
            if args.gpu is not None:
                input = input.cuda(args.gpu, non_blocking=True)
            target = target.cuda(args.gpu, non_blocking=True)
            
            # 获取预测
            if model.use_auxiliary_head:
                features, _ = model(input, target, return_loss=False)
            else:
                features = model(input, target, return_loss=False)
            
            _, pred = features.topk(1, 1, True, True)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_targets.extend(target.cpu().numpy())
    
    # 计算混淆矩阵
    cm = sklearn_confusion_matrix(all_targets, all_preds, labels=list(range(1000)))
    cm = torch.from_numpy(cm).float().cuda(args.gpu)
    
    # 更新模型中的混淆矩阵
    for module in model.modules():
        if isinstance(module, CounterfactualClassAwareSELayer):
            module.confusion_matrix = cm
            print("✓ Confusion matrix updated")
            break
    
    model.train()


def adjust_learning_rate(optimizer, epoch, args):
    """学习率调度"""
    lr = args.lr
    if epoch >= 20:
        lr = args.lr * 0.1
    if epoch >= 25:
        lr = args.lr * 0.01
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def adjust_learning_rate_aux(optimizer, epoch, args):
    """辅助分类头学习率调度"""
    lr = args.lr * 0.5
    if epoch >= 20:
        lr = args.lr * 0.05
    if epoch >= 25:
        lr = args.lr * 0.005
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def get_loss_weights(epoch, total_epochs, base_inv_weight):
    """
    动态损失权重调度 (ImageNet专用)
    
    关键调整:
    - 2个CAM模块 → 损失累加2次 → 需要更小的权重
    - ImageNet更复杂 → 需要更保守的正则化
    - CIFAR使用 inv_weight=200, mod_weight=40
    - ImageNet使用 inv_weight=2.5-5.0, mod_weight=1.5 (降低40-80倍)
    """
    # 不变性损失权重：逐渐增加 (最大值降低到原来的1/40)
    # base_inv_weight默认5.0,但因为有2个CAM,实际权重是10.0
    # 相比CIFAR的200,降低了20倍
    inv_weight = base_inv_weight * min(1.0, epoch / (total_epochs * 0.3))
    
    # 调制损失权重：保持稳定 (降低到原来的1/27)
    # 2个CAM累加后是3.0,相比CIFAR的40,降低了13倍
    mod_weight = 1.5
    
    return inv_weight, mod_weight


def save_checkpoint(args, state, is_best):
    """保存checkpoint"""
    filename = os.path.join(args.root_model, args.store_name, 'checkpoint.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(args.root_model, args.store_name, 'model_best.pth.tar')
        torch.save(state, best_filename)
        print(f"✓ Saved best model to {best_filename}")


class AverageMeter:
    """计算并存储平均值和当前值"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
        return fmtstr.format(**self.__dict__)


def accuracy(output, target, topk=(1,)):
    """计算top-k准确率"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


if __name__ == '__main__':
    main()