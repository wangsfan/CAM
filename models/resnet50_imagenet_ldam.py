"""
ResNet50 for ImageNet-LT with LDAM-DRW + Counterfactual Class-Aware Attention

This model is compatible with CUDA_LTR's LDAM-DRW checkpoint and adds:
1. Counterfactual class-aware channel attention
2. Auxiliary head for top-k inference
3. Configurable attention insertion positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn import Parameter

# Import the counterfactual attention module
import sys
import os
sys.path.append(os.path.dirname(__file__))
from resnet_cifar import CounterfactualClassAwareSELayer


class NormedLinear(nn.Module):
    """Normalized Linear Layer for LDAM loss"""
    def __init__(self, in_features, out_features):
        super(NormedLinear, self).__init__()
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

    def forward(self, x):
        out = F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))
        return out


class CounterfactualClassAwareSELayer_ImageNet(CounterfactualClassAwareSELayer):
    """
    ImageNet专用的反事实类调制注意力模块
    继承自CIFAR版本,修复ImageNet-LT (1000类)的张量形状问题
    """
    
    def generate_counterfactual(self, x_pooled, target_class, confusion_matrix=None):
        """ImageNet专用版本:修复混淆矩阵选择时的张量形状问题"""
        batch_size = x_pooled.size(0)
        device = x_pooled.device

        if confusion_matrix is not None and self.training:
            counterfactual_classes = []
            for cls in target_class:
                cls_item = cls.item() if torch.is_tensor(cls) else cls
                
                # 判断是否为尾部类别
                if hasattr(self, 'class_frequencies') and self.class_frequencies is not None and self.class_frequencies[cls_item] < 50:
                    # 尾部类别:从相似频率的类别中随机选择
                    similar_freq_classes = []
                    for c in range(self.num_classes):
                        if 10 < self.class_frequencies[c] < 100 and c != cls_item:
                            similar_freq_classes.append(c)
                    
                    if len(similar_freq_classes) > 0:
                        cf_cls = torch.tensor([similar_freq_classes[torch.randint(0, len(similar_freq_classes), (1,)).item()]],
                                             device=device)
                    else:
                        cf_cls = torch.randint(0, self.num_classes, (1,), device=device)
                else:
                    # 头部/中部类别:使用混淆矩阵选择
                    confused_classes = confusion_matrix[cls].topk(3)[1]
                    
                    # 过滤掉尾部类别,统一处理张量形状
                    if hasattr(self, 'class_frequencies') and self.class_frequencies is not None:
                        valid_confused = []
                        for c in confused_classes:
                            c_item = c.item() if torch.is_tensor(c) else c
                            if self.class_frequencies[c_item] >= 50:
                                valid_confused.append(c_item)
                        
                        if len(valid_confused) > 0:
                            idx = torch.randint(0, len(valid_confused), (1,), device=device).item()
                            cf_cls = torch.tensor([valid_confused[idx]], device=device)
                        else:
                            idx = torch.randint(0, 3, (1,), device=device).item()
                            c_val = confused_classes[idx].item() if torch.is_tensor(confused_classes[idx]) else confused_classes[idx]
                            cf_cls = torch.tensor([c_val], device=device)
                    else:
                        idx = torch.randint(0, 3, (1,), device=device).item()
                        c_val = confused_classes[idx].item() if torch.is_tensor(confused_classes[idx]) else confused_classes[idx]
                        cf_cls = torch.tensor([c_val], device=device)
                
                counterfactual_classes.append(cf_cls)
            
            counterfactual_classes = torch.stack(counterfactual_classes).squeeze(-1)
        else:
            counterfactual_classes = torch.randint(0, self.num_classes, (batch_size,), device=device)

        # 自适应λ:根据原型距离调整
        current_prototypes = self.class_prototypes[target_class]
        counterfactual_prototypes = self.class_prototypes[counterfactual_classes]
        prototype_diff = counterfactual_prototypes - current_prototypes

        # 持续注入随机性
        if self.training:
            diff_norm_original = torch.norm(prototype_diff, dim=1, keepdim=True)
            noise_scale = 0.5 * (diff_norm_original.mean() + 0.5)
            random_noise = torch.randn_like(prototype_diff) * noise_scale
            prototype_diff = prototype_diff + random_noise
            diff_norm = torch.norm(prototype_diff, dim=1, keepdim=True)
            self.debug_diff_norm = diff_norm.mean()
        else:
            diff_norm = torch.norm(prototype_diff, dim=1, keepdim=True)

        adaptive_lambda = torch.clamp(self.counterfactual_lambda / (diff_norm + 1e-6), 0.2, 1.0)
        prototype_diff = prototype_diff.unsqueeze(-1).unsqueeze(-1)
        adaptive_lambda = adaptive_lambda.unsqueeze(-1).unsqueeze(-1)
        counterfactual_features = x_pooled + adaptive_lambda * prototype_diff

        return counterfactual_features


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class Bottleneck(nn.Module):
    """标准Bottleneck(用于ResNet50)"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None):
        super(Bottleneck, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class BottleneckWithAttention(nn.Module):
    """带反事实注意力的Bottleneck"""
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, groups=1,
                 base_width=64, dilation=1, norm_layer=None,
                 use_class_attention=False, num_classes=1000,
                 class_frequencies=None, use_modulation=True,
                 class_agnostic=False, use_counterfactual=True):
        super(BottleneckWithAttention, self).__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.)) * groups
        
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        
        # 反事实类感知注意力模块(ImageNet专用版本)
        self.use_class_attention = use_class_attention
        if use_class_attention:
            self.attention = CounterfactualClassAwareSELayer_ImageNet(
                planes * self.expansion,
                reduction=16,
                num_classes=num_classes,
                class_frequencies=class_frequencies,
                use_modulation=use_modulation,
                class_agnostic=class_agnostic,
                use_counterfactual=use_counterfactual)

    def forward(self, x, target_class=None, return_loss=False):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn3(out)
        
        invariance_loss = None
        modulation_loss = None
        diversity_loss = None
        
        # 应用注意力模块
        if self.use_class_attention:
            if return_loss:
                out, inv_loss, mod_loss, div_loss = self.attention(
                    out, target_class, return_loss=True)
                if inv_loss is not None:
                    invariance_loss = inv_loss
                if mod_loss is not None:
                    modulation_loss = mod_loss
                if div_loss is not None:
                    diversity_loss = div_loss
            else:
                out = self.attention(out, target_class, return_loss=False)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        
        if return_loss:
            return out, invariance_loss, modulation_loss, diversity_loss
        else:
            return out


class ResNet50_ImageNet_LDAM(nn.Module):
    """
    ResNet50 for ImageNet-LT with LDAM-DRW + Counterfactual Attention
    
    关键参数:
    - attention_layer: 插入注意力的层索引(1, 2, 3, 4)
    - attention_blocks: 该层中哪些block使用注意力(例如[2, 3]表示第2和第3个block)
    - auxiliary_head_layer: 辅助分类头从哪一层提取特征(1, 2, 3, 4, 'early')
    """

    def __init__(self, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None, use_norm=True, use_class_attention=False, 
                 class_frequencies=None, use_modulation=True, class_agnostic=False, 
                 use_counterfactual=True, use_auxiliary_head=False, 
                 attention_layer=4, attention_blocks=None, auxiliary_head_layer='early'):
        super(ResNet50_ImageNet_LDAM, self).__init__()
        
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        
        self.num_classes = num_classes
        self.use_class_attention = use_class_attention
        self.use_modulation = use_modulation
        self.class_agnostic = class_agnostic
        self.use_counterfactual = use_counterfactual
        self.use_auxiliary_head = use_auxiliary_head
        self.attention_layer = attention_layer
        self.attention_blocks = attention_blocks if attention_blocks is not None else []
        self.auxiliary_head_layer = auxiliary_head_layer
        self.use_norm = use_norm
        
        self.inplanes = 64
        self.dilation = 1
        if replace_stride_with_dilation is None:
            replace_stride_with_dilation = [False, False, False]
        
        self.groups = groups
        self.base_width = width_per_group
        
        # Stem
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # 构建各层 - ResNet50: [3, 4, 6, 3]
        self.layer1 = self._make_layer(Bottleneck, 64, 3, layer_idx=1,
                                       class_frequencies=class_frequencies)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2, layer_idx=2,
                                       dilate=replace_stride_with_dilation[0],
                                       class_frequencies=class_frequencies)
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=2, layer_idx=3,
                                       dilate=replace_stride_with_dilation[1],
                                       class_frequencies=class_frequencies)
        self.layer4 = self._make_layer(Bottleneck, 512, 3, stride=2, layer_idx=4,
                                       dilate=replace_stride_with_dilation[2],
                                       class_frequencies=class_frequencies)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类头(使用NormedLinear for LDAM)
        if use_norm:
            self.fc = NormedLinear(512 * Bottleneck.expansion, num_classes)
        else:
            self.fc = nn.Linear(512 * Bottleneck.expansion, num_classes)
        
        # 辅助分类头(用于Top-K推理)
        if use_auxiliary_head:
            aux_dim = self._get_auxiliary_head_dim(auxiliary_head_layer)
            self.auxiliary_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(aux_dim, num_classes)
            )
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck) or isinstance(m, BottleneckWithAttention):
                    nn.init.constant_(m.bn3.weight, 0)
        
        # 注册log_prior用于logits调整
        if class_frequencies is not None:
            prior = np.array(class_frequencies) / np.sum(class_frequencies)
            self.register_buffer('log_prior', torch.tensor(np.log(prior + 1e-8)).float())
        else:
            self.log_prior = None

    def _get_auxiliary_head_dim(self, layer):
        """获取辅助分类头的输入维度"""
        if layer == 'early':
            return 64  # conv1输出
        elif layer == 1:
            return 64 * Bottleneck.expansion  # 256
        elif layer == 2:
            return 128 * Bottleneck.expansion  # 512
        elif layer == 3:
            return 256 * Bottleneck.expansion  # 1024
        elif layer == 4:
            return 512 * Bottleneck.expansion  # 2048
        else:
            raise ValueError(f"Invalid auxiliary_head_layer: {layer}")

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False,
                    layer_idx=1, class_frequencies=None):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )
        
        layers = []
        # 判断是否在当前层使用注意力
        use_attention_in_layer = (self.use_class_attention and 
                                   layer_idx == self.attention_layer)
        
        for i in range(blocks):
            # 判断当前block是否使用注意力
            use_attention_in_block = (use_attention_in_layer and 
                                      i in self.attention_blocks)
            
            if i == 0:
                # 第一个block可能有downsample
                if use_attention_in_block:
                    layers.append(BottleneckWithAttention(
                        self.inplanes, planes, stride, downsample, self.groups,
                        self.base_width, previous_dilation, norm_layer,
                        use_class_attention=True,
                        num_classes=self.num_classes,
                        class_frequencies=class_frequencies,
                        use_modulation=self.use_modulation,
                        class_agnostic=self.class_agnostic,
                        use_counterfactual=self.use_counterfactual))
                else:
                    layers.append(block(
                        self.inplanes, planes, stride, downsample, self.groups,
                        self.base_width, previous_dilation, norm_layer))
            else:
                # 后续block
                if use_attention_in_block:
                    layers.append(BottleneckWithAttention(
                        self.inplanes, planes, groups=self.groups,
                        base_width=self.base_width, dilation=self.dilation,
                        norm_layer=norm_layer,
                        use_class_attention=True,
                        num_classes=self.num_classes,
                        class_frequencies=class_frequencies,
                        use_modulation=self.use_modulation,
                        class_agnostic=self.class_agnostic,
                        use_counterfactual=self.use_counterfactual))
                else:
                    layers.append(block(
                        self.inplanes, planes, groups=self.groups,
                        base_width=self.base_width, dilation=self.dilation,
                        norm_layer=norm_layer))
            
            self.inplanes = planes * block.expansion
        
        return nn.ModuleList(layers)

    def _extract_auxiliary_features(self, x):
        """提取辅助分类头的特征"""
        if self.auxiliary_head_layer == 'early':
            out = self.conv1(x)
            out = self.bn1(out)
            out = self.relu(out)
            return out
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        if self.auxiliary_head_layer >= 1:
            for layer in self.layer1:
                out = layer(out)
        if self.auxiliary_head_layer >= 2:
            for layer in self.layer2:
                out = layer(out)
        if self.auxiliary_head_layer >= 3:
            for layer in self.layer3:
                out = layer(out)
        if self.auxiliary_head_layer >= 4:
            for layer in self.layer4:
                out = layer(out)
        
        return out

    def forward(self, x, target_class=None, return_loss=False, 
                use_topk_inference=False, k=10, tau_aux=0.0, tau_main=0.5):
        """前向传播"""
        # Top-k推理(测试时)
        if use_topk_inference and self.use_auxiliary_head and not self.training:
            return self._topk_inference(x, k, tau_aux=tau_aux, tau_main=tau_main)
        
        # 标准前向传播
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        invariance_loss = torch.tensor(0.0).cuda() if return_loss else None
        modulation_loss = torch.tensor(0.0).cuda() if return_loss else None
        diversity_loss = torch.tensor(0.0).cuda() if return_loss else None
        
        # 逐层前向传播
        for layer_idx, layer_module in enumerate([self.layer1, self.layer2, 
                                                    self.layer3, self.layer4], 1):
            for block in layer_module:
                if hasattr(block, 'use_class_attention') and block.use_class_attention:
                    if return_loss:
                        out, inv, mod, div = block(out, target_class, return_loss=True)
                        if inv is not None: invariance_loss += inv
                        if mod is not None: modulation_loss += mod
                        if div is not None: diversity_loss += div
                    else:
                        out = block(out, target_class, return_loss=False)
                else:
                    out = block(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        
        if return_loss:
            return out, invariance_loss, modulation_loss, diversity_loss
        else:
            return out

    def _topk_inference(self, x, k=10, tau_aux=0.0, tau_main=0.5):
        """Top-K推理"""
        batch_size = x.size(0)
        device = x.device
        
        # 1. 提取辅助特征并预测Top-K候选
        aux_features = self._extract_auxiliary_features(x)
        aux_logits = self.auxiliary_head(aux_features)
        
        if hasattr(self, 'log_prior') and self.log_prior is not None:
            aux_logits = aux_logits - tau_aux * self.log_prior
        
        aux_probs = F.softmax(aux_logits, dim=1)
        topk_probs, topk_classes = torch.topk(aux_probs, k, dim=1)
        
        # 2. 对每个候选类别进行完整前向传播
        expanded_x = x.unsqueeze(1).expand(-1, k, -1, -1, -1)
        expanded_x = expanded_x.reshape(batch_size * k, 3, 224, 224)
        expanded_classes = topk_classes.reshape(batch_size * k)
        
        # 前向传播
        out = self.conv1(expanded_x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        for layer_module in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_module:
                if hasattr(block, 'use_class_attention') and block.use_class_attention:
                    out = block(out, expanded_classes, return_loss=False)
                else:
                    out = block(out)
        
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        out = out * 30.0  # 尺度缩放
        out = out.view(batch_size, k, self.num_classes)
        
        # 3. 主头去偏并选择最佳候选
        if hasattr(self, 'log_prior') and self.log_prior is not None:
            out = out - tau_main * self.log_prior.view(1, 1, -1)
        
        probs = F.softmax(out, dim=2)
        max_probs, _ = probs.max(dim=2)
        best_candidate_indices = max_probs.argmax(dim=1)
        
        batch_indices = torch.arange(batch_size, device=device)
        final_output = out[batch_indices, best_candidate_indices]
        
        return final_output


def resnet50_imagenet_ldam(num_classes=1000, pretrained=False, use_norm=True,
                            use_class_attention=False, class_frequencies=None,
                            use_modulation=True, class_agnostic=False,
                            use_counterfactual=True, use_auxiliary_head=False,
                            attention_layer=4, attention_blocks=None,
                            auxiliary_head_layer='early', **kwargs):
    """
    ResNet-50 for ImageNet-LT with LDAM-DRW + Counterfactual Attention
    
    Args:
        use_norm: 使用NormedLinear(LDAM需要)
        attention_layer: 插入注意力的层(1, 2, 3, 4)
        attention_blocks: 该层中使用注意力的block索引列表
        auxiliary_head_layer: 辅助头从哪层提取特征('early', 1, 2, 3, 4)
    
    示例:
        # 在layer4的最后两个block插入注意力
        model = resnet50_imagenet_ldam(attention_layer=4, attention_blocks=[1, 2])
    """
    if attention_blocks is None:
        # 默认:在指定层的最后两个block使用注意力
        layer_blocks = {1: 3, 2: 4, 3: 6, 4: 3}  # ResNet50的配置
        num_blocks = layer_blocks.get(attention_layer, 3)
        attention_blocks = [num_blocks - 2, num_blocks - 1]
    
    model = ResNet50_ImageNet_LDAM(
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=use_class_attention,
        class_frequencies=class_frequencies,
        use_modulation=use_modulation,
        class_agnostic=class_agnostic,
        use_counterfactual=use_counterfactual,
        use_auxiliary_head=use_auxiliary_head,
        attention_layer=attention_layer,
        attention_blocks=attention_blocks,
        auxiliary_head_layer=auxiliary_head_layer,
        **kwargs)
    return model