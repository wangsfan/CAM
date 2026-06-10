"""
ResNet for ImageNet-LT with Counterfactual Class-Aware Modulation (CAM)
三模块架构: ResNet_FE + Classifier + LWS (与MiSLAS兼容)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn import Parameter
import numpy as np

try:
    from torch.hub import load_state_dict_from_url
except ImportError:
    from torch.utils.model_zoo import load_url as load_state_dict_from_url


__all__ = ['ResNet50_FE_CAM', 'Classifier', 'LearnableWeightScaling', 'resnet50_fe_cam']


model_urls = {
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}


def conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class CounterfactualClassAwareSELayer(nn.Module):
    """
    反事实推理 + 类别感知注意力模块 (ImageNet版本)
    """

    def __init__(self, channel, reduction=16, num_classes=1000,
                 class_frequencies=None, use_modulation=True,
                 class_agnostic=False, use_counterfactual=True):
        super(CounterfactualClassAwareSELayer, self).__init__()
        self.channel = channel
        self.reduction = reduction
        self.num_classes = num_classes
        self.use_modulation = use_modulation
        self.class_agnostic = class_agnostic
        self.use_counterfactual = use_counterfactual

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 存储类别频率
        if class_frequencies is not None:
            self.register_buffer('class_frequencies', torch.tensor(class_frequencies, dtype=torch.float32))
        else:
            self.class_frequencies = None

        # 反事实推理模块
        if self.use_counterfactual:
            # 类别原型
            self.register_buffer('class_prototypes', torch.zeros(num_classes, channel))
            self.register_buffer('prototype_momentum', torch.tensor(0.5))
            self.register_buffer('prototype_initialized', torch.zeros(num_classes, dtype=torch.bool))

            # 混淆矩阵
            self.register_buffer('confusion_matrix', None)

            # 反事实混合权重
            self.counterfactual_lambda = nn.Parameter(torch.tensor(1.0))

            # 调试统计
            self.register_buffer('debug_diff_norm', torch.tensor(0.0))
            self.register_buffer('debug_inv_loss', torch.tensor(0.0))

            # 因果不变注意力网络
            self.causal_attention_net = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=False),
                nn.Sigmoid()
            )
        else:
            # 标准 SE 模块
            self.fc = nn.Sequential(
                nn.Conv2d(channel, channel // reduction, kernel_size=1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(channel // reduction, channel, kernel_size=1, bias=False),
                nn.Sigmoid()
            )

        # 类别感知调制模块
        if self.use_modulation:
            if self.class_agnostic:
                self.class_modulation = nn.Parameter(torch.Tensor(1, channel))
                nn.init.normal_(self.class_modulation, mean=0.0, std=0.1)
            else:
                self.class_modulation = nn.Embedding(num_classes, channel)
                nn.init.normal_(self.class_modulation.weight, mean=0.0, std=0.1)

            self.modulation_scale = nn.Parameter(torch.tensor(1.0))

        # 类别频率权重
        if class_frequencies is not None:
            freq_weights = 1.0 / (np.array(class_frequencies) + 1e-8)
            freq_weights = freq_weights / np.mean(freq_weights)
            freq_weights = np.clip(freq_weights, 0.5, 3.0)
            self.register_buffer('freq_weights', torch.tensor(freq_weights, dtype=torch.float))
        else:
            self.freq_weights = None

    def update_class_prototypes(self, x_pooled, target_class):
        """改进的原型更新：考虑类别频率"""
        if not self.training:
            return

        with torch.no_grad():
            x_flat = x_pooled.squeeze(-1).squeeze(-1)

            for cls in range(self.num_classes):
                mask = (target_class == cls)
                if mask.sum() > 0:
                    cls_features = x_flat[mask].mean(dim=0)

                    if self.freq_weights is not None:
                        adaptive_momentum = self.prototype_momentum * (1.0 / self.freq_weights[cls])
                        adaptive_momentum = torch.clamp(adaptive_momentum, 0.3, 0.7)
                    else:
                        adaptive_momentum = self.prototype_momentum

                    if not self.prototype_initialized[cls]:
                        self.class_prototypes[cls] = cls_features
                        self.prototype_initialized[cls] = True
                    else:
                        self.class_prototypes[cls] = (
                                adaptive_momentum * self.class_prototypes[cls] +
                                (1 - adaptive_momentum) * cls_features
                        )

    def generate_counterfactual(self, x_pooled, target_class, confusion_matrix=None):
        """基于混淆矩阵选择反事实类别"""
        batch_size = x_pooled.size(0)
        device = x_pooled.device

        if confusion_matrix is not None and self.training:
            counterfactual_classes = []
            for cls in target_class:
                cls_item = cls.item() if torch.is_tensor(cls) else cls
                
                # 判断是否为尾部类别
                if hasattr(self, 'class_frequencies') and self.class_frequencies is not None and self.class_frequencies[cls_item] < 50:
                    # 尾部类别：从相似频率的类别中随机选择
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
                    # 头部/中部类别：使用混淆矩阵选择
                    confused_classes = confusion_matrix[cls].topk(3)[1]
                    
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

        # 自适应λ
        current_prototypes = self.class_prototypes[target_class]
        counterfactual_prototypes = self.class_prototypes[counterfactual_classes]
        prototype_diff = counterfactual_prototypes - current_prototypes

        # 训练时注入随机性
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

    def compute_invariance_loss(self, attention_original, attention_counterfactual, target_class):
        """不变性损失 + 多样性损失"""
        attn_orig = attention_original.squeeze(-1).squeeze(-1)
        attn_cf = attention_counterfactual.squeeze(-1).squeeze(-1)

        attn_cf_detached = attn_cf.detach()

        k = self.channel // 4
        _, top_indices = torch.topk(attn_orig, k, dim=1)

        batch_size = attn_orig.size(0)
        inv_loss = 0
        for i in range(batch_size):
            important_channels_orig = attn_orig[i, top_indices[i]]
            important_channels_cf = attn_cf_detached[i, top_indices[i]]
            inv_loss += F.mse_loss(important_channels_orig, important_channels_cf)

        inv_loss = inv_loss / batch_size

        diversity_loss = self.compute_diversity_penalty(attn_orig, margin=0.2)

        if self.freq_weights is not None:
            class_weights = self.freq_weights[target_class]
            inv_loss = inv_loss * class_weights.mean()
            diversity_loss = diversity_loss * class_weights.mean()

        if self.training:
            self.debug_inv_loss = inv_loss.detach()

        return inv_loss, diversity_loss

    def compute_diversity_penalty(self, attention, margin=0.2):
        """多样性损失"""
        std_per_sample = attention.std(dim=1)
        mean_std = std_per_sample.mean()
        diversity_loss = torch.clamp(margin - mean_std, min=0.0)
        return diversity_loss

    def compute_modulation_loss(self, modulated_original, modulated_counterfactual, target_class):
        """调制层一致性损失"""
        mod_orig = modulated_original.squeeze(-1).squeeze(-1)
        mod_cf = modulated_counterfactual.squeeze(-1).squeeze(-1)

        soft_stop_grad_ratio = 0.9
        mod_cf_soft_detached = (soft_stop_grad_ratio * mod_cf.detach() +
                                (1 - soft_stop_grad_ratio) * mod_cf)

        k = self.channel // 4
        _, top_indices = torch.topk(mod_orig, k, dim=1)

        batch_size = mod_orig.size(0)
        mod_loss = 0
        for i in range(batch_size):
            important_orig = mod_orig[i, top_indices[i]]
            important_cf = mod_cf_soft_detached[i, top_indices[i]]
            mod_loss += F.mse_loss(important_orig, important_cf)

        mod_loss = mod_loss / batch_size

        if self.freq_weights is not None:
            class_weights = self.freq_weights[target_class]
            mod_loss = mod_loss * class_weights.mean()

        return mod_loss

    def forward(self, x, target_class=None, return_loss=False):
        """
        前向传播
        
        Args:
            x: 输入特征 [B, C, H, W]
            target_class: 目标类别 [B]
            return_loss: 是否返回辅助损失
            
        Returns:
            如果return_loss=True: (modulated_features, inv_loss, mod_loss, div_loss)
            否则: modulated_features
        """
        batch_size = x.size(0)
        x_pooled = self.avg_pool(x)

        if self.use_counterfactual and target_class is not None:
            # 更新类别原型
            self.update_class_prototypes(x_pooled, target_class)

            # 生成反事实特征
            counterfactual_features = self.generate_counterfactual(
                x_pooled, target_class, self.confusion_matrix)

            # 计算注意力
            attention_original = self.causal_attention_net(x_pooled)
            attention_counterfactual = self.causal_attention_net(counterfactual_features)

            # 应用注意力
            x_attended = x * attention_original

            # 类别调制
            if self.use_modulation:
                if self.class_agnostic:
                    class_mod = self.class_modulation.expand(batch_size, -1)
                else:
                    class_mod = self.class_modulation(target_class)
                
                class_mod = class_mod.unsqueeze(-1).unsqueeze(-1)
                class_mod = torch.tanh(class_mod * self.modulation_scale)
                modulated_original = x_attended * (1 + class_mod)
                
                # 反事实分支的调制
                x_cf_attended = x * attention_counterfactual
                modulated_counterfactual = x_cf_attended * (1 + class_mod)
            else:
                modulated_original = x_attended
                modulated_counterfactual = x * attention_counterfactual

            if return_loss:
                inv_loss, div_loss = self.compute_invariance_loss(
                    attention_original, attention_counterfactual, target_class)
                mod_loss = self.compute_modulation_loss(
                    modulated_original, modulated_counterfactual, target_class) if self.use_modulation else None
                return modulated_original, inv_loss, mod_loss, div_loss
            else:
                return modulated_original
        else:
            # 标准SE或无注意力
            if hasattr(self, 'fc'):
                attention = self.fc(x_pooled)
                return x * attention
            else:
                return x


class Bottleneck(nn.Module):
    """标准Bottleneck（用于ResNet50/101/152）"""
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
        
        # 反事实类感知注意力模块
        self.use_class_attention = use_class_attention
        if use_class_attention:
            self.attention = CounterfactualClassAwareSELayer(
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


class ResNet50_FE_CAM(nn.Module):
    """
    ResNet50特征提取器 + CAM模块 (与MiSLAS兼容)
    只输出特征,不包含分类头
    """

    def __init__(self, num_classes=1000, zero_init_residual=False,
                 groups=1, width_per_group=64, replace_stride_with_dilation=None,
                 norm_layer=None, use_class_attention=False, class_frequencies=None,
                 use_modulation=True, class_agnostic=False, use_counterfactual=True,
                 use_auxiliary_head=False):
        super(ResNet50_FE_CAM, self).__init__()
        
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        
        self.num_classes = num_classes
        self.use_class_attention = use_class_attention
        self.use_auxiliary_head = use_auxiliary_head
        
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
        
        # 构建各层 (Layer4的最后一个block使用CAM)
        self.layer1 = self._make_layer(Bottleneck, 64, 3)
        self.layer2 = self._make_layer(Bottleneck, 128, 4, stride=2,
                                       dilate=replace_stride_with_dilation[0])
        self.layer3 = self._make_layer(Bottleneck, 256, 6, stride=2,
                                       dilate=replace_stride_with_dilation[1])
        
        # Layer4: 最后一个block使用CAM
        self.layer4 = self._make_layer_with_cam(
            Bottleneck, BottleneckWithAttention, 512, 3, stride=2,
            dilate=replace_stride_with_dilation[2],
            use_class_attention=use_class_attention,
            num_classes=num_classes,
            class_frequencies=class_frequencies,
            use_modulation=use_modulation,
            class_agnostic=class_agnostic,
            use_counterfactual=use_counterfactual)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 辅助分类头（用于Top-K推理）
        if use_auxiliary_head:
            self.auxiliary_head = nn.Linear(2048, num_classes)
        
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

    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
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
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))
        
        return nn.Sequential(*layers)

    def _make_layer_with_cam(self, block, cam_block, planes, blocks, stride=1, dilate=False,
                             use_class_attention=False, num_classes=1000,
                             class_frequencies=None, use_modulation=True,
                             class_agnostic=False, use_counterfactual=True):
        """
        Layer4: 第1和第2个block使用CAM (参考GLMC和CIFAR的成功设计)
        
        关键改进:
        - 使用2个CAM模块而不是1个,提供更强的正则化
        - 参考CIFAR: Layer3的blocks [2,3]使用CAM
        - 参考GLMC: attention_blocks=[1,2]
        """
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
        
        # 第0个block (标准block,有downsample)
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        
        # 第1和第2个block使用CAM (参考GLMC和CIFAR)
        cam_blocks = [1, 2] if blocks >= 3 else [1]  # Layer4有3个blocks
        
        for i in range(1, blocks):
            if use_class_attention and i in cam_blocks:
                # 使用CAM block
                layers.append(cam_block(
                    self.inplanes, planes, groups=self.groups,
                    base_width=self.base_width, dilation=self.dilation,
                    norm_layer=norm_layer,
                    use_class_attention=True,
                    num_classes=num_classes,
                    class_frequencies=class_frequencies,
                    use_modulation=use_modulation,
                    class_agnostic=class_agnostic,
                    use_counterfactual=use_counterfactual))
            else:
                # 标准block
                layers.append(block(self.inplanes, planes, groups=self.groups,
                                    base_width=self.base_width, dilation=self.dilation,
                                    norm_layer=norm_layer))
        
        return nn.ModuleList(layers)

    def forward(self, x, target_class=None, return_loss=False):
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, 224, 224]
            target_class: 目标类别（训练时使用）
            return_loss: 是否返回辅助损失
            
        Returns:
            如果return_loss=True: (features, aux_logits, inv_loss, mod_loss, div_loss)
            否则: (features, aux_logits) 或 features
        """
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Backbone
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        # Layer4 with CAM (多个CAM模块,损失累加)
        invariance_loss = torch.tensor(0.0, device=x.device)
        modulation_loss = torch.tensor(0.0, device=x.device)
        diversity_loss = torch.tensor(0.0, device=x.device)
        
        for i, layer in enumerate(self.layer4):
            if hasattr(layer, 'use_class_attention') and layer.use_class_attention:
                # CAM block
                if return_loss:
                    x, inv_loss, mod_loss, div_loss = layer(x, target_class, return_loss=True)
                    # 累加多个CAM的损失 (参考CIFAR实现)
                    if inv_loss is not None:
                        invariance_loss = invariance_loss + inv_loss
                    if mod_loss is not None:
                        modulation_loss = modulation_loss + mod_loss
                    if div_loss is not None:
                        diversity_loss = diversity_loss + div_loss
                else:
                    x = layer(x, target_class, return_loss=False)
            else:
                # 标准block
                x = layer(x)
        
        # Global average pooling
        x = self.avgpool(x)
        features = torch.flatten(x, 1)  # [B, 2048]
        
        # 辅助分类头
        aux_logits = None
        if self.use_auxiliary_head:
            aux_logits = self.auxiliary_head(features)
        
        if return_loss:
            return features, aux_logits, invariance_loss, modulation_loss, diversity_loss
        else:
            if self.use_auxiliary_head:
                return features, aux_logits
            else:
                return features


class Classifier(nn.Module):
    """标准Linear分类器"""
    def __init__(self, feat_in, num_classes):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(feat_in, num_classes)

    def forward(self, x):
        x = self.fc(x)
        return x


class LearnableWeightScaling(nn.Module):
    """可学习权重缩放 (LWS) - MiSLAS的关键组件"""
    def __init__(self, num_classes):
        super(LearnableWeightScaling, self).__init__()
        self.learned_norm = nn.Parameter(torch.ones(1, num_classes))

    def forward(self, x):
        return self.learned_norm * x


def resnet50_fe_cam(pretrained=False, num_classes=1000, **kwargs):
    """
    构建ResNet50特征提取器 + CAM
    
    Args:
        pretrained: 是否加载ImageNet预训练权重
        num_classes: 类别数
        **kwargs: 其他参数
        
    Returns:
        ResNet50_FE_CAM模型
    """
    model = ResNet50_FE_CAM(num_classes=num_classes, **kwargs)
    
    if pretrained:
        state_dict = load_state_dict_from_url(model_urls['resnet50'], progress=True)
        # 移除fc层的权重
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith('fc.')}
        model.load_state_dict(state_dict, strict=False)
        print("=> Loaded ImageNet pretrained weights (backbone only)")
    
    return model