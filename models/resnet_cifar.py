'''
Properly implemented ResNet for CIFAR10 as described in paper [1].
The implementation and structure of this file is hugely influenced by [2]
which is implemented for ImageNet and doesn't have option A for identity.
Moreover, most of the implementations on the web is copy-paste from
torchvision's resnet and has wrong number of params.
Proper ResNet-s for CIFAR10 (for fair comparision and etc.) has following
number of layers and parameters:
name      | layers | params
ResNet20  |    20  | 0.27M
ResNet32  |    32  | 0.46M
ResNet44  |    44  | 0.66M
ResNet56  |    56  | 0.85M
ResNet110 |   110  |  1.7M
ResNet1202|  1202  | 19.4m
which this implementation indeed has.
Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
[2] https://github.com/pytorch/vision/blob/master/torchvision/models/resnet.py
If you use this implementation in you work, please don't forget to mention the
author, Yerlan Idelbayev.
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn import Parameter
import numpy as np

__all__ = ['ResNet_s', 'resnet20', 'resnet32', 'resnet44', 'resnet56', 'resnet110', 'resnet1202']


def _weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear) or isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight)



def compute_mutual_information(channel_weights, class_frequencies):
    """
    计算通道权重与类别频率之间的互信息
    互信息越小表示通道权重与类别分布越独立
    """
    if class_frequencies is None:
        return torch.tensor(0.0).to(channel_weights.device)

    # 归一化类别频率
    class_probs = class_frequencies / class_frequencies.sum()

    # 计算通道权重的分布
    weight_probs = F.softmax(channel_weights, dim=0)

    # 计算联合分布
    joint_probs = torch.outer(weight_probs, class_probs)

    # 计算边缘分布
    weight_marginal = weight_probs
    class_marginal = class_probs

    # 计算互信息
    mi = 0.0
    for i in range(len(weight_marginal)):
        for j in range(len(class_marginal)):
            if joint_probs[i, j] > 1e-12 and weight_marginal[i] > 1e-12 and class_marginal[j] > 1e-12:
                mi += joint_probs[i, j] * torch.log(joint_probs[i, j] / (weight_marginal[i] * class_marginal[j]))

    return mi



class NormedLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super(NormedLinear, self).__init__()
        self.weight = Parameter(torch.Tensor(in_features, out_features))
        self.weight.data.uniform_(-1, 1).renorm_(2, 1, 1e-5).mul_(1e5)

    def forward(self, x):
        out = F.normalize(x, dim=1).mm(F.normalize(self.weight, dim=0))
        return out


class LambdaLayer(nn.Module):

    def __init__(self, lambd):
        super(LambdaLayer, self).__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


class CounterfactualClassAwareSELayer(nn.Module):
    """
    反事实推理 + 类别感知注意力模块

    核心思想：
    1. 反事实去偏：生成反事实特征 f' = f + λ(μ_y' - μ_y)，学习因果不变的注意力
    2. 类别调制：增强类别特定的判别性特征

    训练：为每个样本生成反事实版本，学习对类别变化不敏感的注意力
    测试：不需要类别信息，使用学到的因果不变注意力
    """

    def __init__(self, channel, reduction=16, num_classes=100,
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
        
        # 【改进】存储类别频率，用于类别感知的反事实选择
        if class_frequencies is not None:
            self.register_buffer('class_frequencies', torch.tensor(class_frequencies, dtype=torch.float32))
        else:
            self.class_frequencies = None

        # 反事实推理模块
        if self.use_counterfactual:
            # 类别原型（每个类别的特征中心），使用 EMA 更新
            self.register_buffer('class_prototypes', torch.zeros(num_classes, channel))
            self.register_buffer('prototype_momentum', torch.tensor(0.5))  # 降低momentum加快更新
            self.register_buffer('prototype_initialized', torch.zeros(num_classes, dtype=torch.bool))

            # 混淆矩阵（用于选择反事实类别）
            self.register_buffer('confusion_matrix', None)

            # 反事实混合权重（增大基础值）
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

        # 类别频率权重（用于加权反事实损失）
        if class_frequencies is not None:
            self.register_buffer('class_frequencies', torch.tensor(class_frequencies, dtype=torch.float))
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

                    # 根据类别频率调整momentum（降低基础值）
                    if self.freq_weights is not None:
                        # 尾部类别使用更小的momentum（更快更新）
                        adaptive_momentum = self.prototype_momentum * (1.0 / self.freq_weights[cls])
                        adaptive_momentum = torch.clamp(adaptive_momentum, 0.3, 0.7)  # 降低范围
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
        """基于混淆矩阵选择反事实类别（类别感知版本）
        
        【改进】对尾部类别特殊处理：
        - 尾部类别（频率<50）：从相似频率的类别中随机选择，避免被头部类别压制
        - 头部/中部类别：使用混淆矩阵选择，保持当前优势
        """
        batch_size = x_pooled.size(0)
        device = x_pooled.device

        if confusion_matrix is not None and self.training:
            # 选择最容易混淆的类别作为反事实
            counterfactual_classes = []
            for cls in target_class:
                cls_item = cls.item() if torch.is_tensor(cls) else cls
                
                # 【改进】判断是否为尾部类别
                if hasattr(self, 'class_frequencies') and self.class_frequencies is not None and self.class_frequencies[cls_item] < 50:
                    # 尾部类别：从相似频率的类别中随机选择
                    # 避免选择头部类别（频率>500），防止特征被压制
                    similar_freq_classes = []
                    for c in range(self.num_classes):
                        if 10 < self.class_frequencies[c] < 100 and c != cls_item:
                            similar_freq_classes.append(c)
                    
                    if len(similar_freq_classes) > 0:
                        cf_cls = torch.tensor([similar_freq_classes[torch.randint(0, len(similar_freq_classes), (1,)).item()]],
                                             device=device)
                    else:
                        # 回退到随机选择（排除头部类别）
                        cf_cls = torch.randint(0, self.num_classes, (1,), device=device)
                else:
                    # 头部/中部类别：使用混淆矩阵选择
                    confused_classes = confusion_matrix[cls].topk(3)[1]
                    
                    # 【改进】过滤掉尾部类别（避免选择样本过少的类别）
                    if hasattr(self, 'class_frequencies') and self.class_frequencies is not None:
                        valid_confused = []
                        for c in confused_classes:
                            c_item = c.item() if torch.is_tensor(c) else c
                            if self.class_frequencies[c_item] >= 50:
                                valid_confused.append(c)
                        
                        if len(valid_confused) > 0:
                            cf_cls = valid_confused[torch.randint(0, len(valid_confused), (1,), device=device)]
                        else:
                            cf_cls = confused_classes[torch.randint(0, 3, (1,), device=device)]
                    else:
                        cf_cls = confused_classes[torch.randint(0, 3, (1,), device=device)]
                
                counterfactual_classes.append(cf_cls)
            counterfactual_classes = torch.stack(counterfactual_classes).squeeze(-1)
        else:
            # 回退到随机选择
            counterfactual_classes = torch.randint(0, self.num_classes, (batch_size,), device=device)

        # 自适应λ：根据原型距离调整
        current_prototypes = self.class_prototypes[target_class]  # [B, C]
        counterfactual_prototypes = self.class_prototypes[counterfactual_classes]  # [B, C]
        prototype_diff = counterfactual_prototypes - current_prototypes  # [B, C]

        # 【方案1核心】：持续注入随机性，确保反事实特征始终与原始特征有差异
        if self.training:
            # 计算原始差异的范数
            diff_norm_original = torch.norm(prototype_diff, dim=1, keepdim=True)  # [B, 1]

            # 生成随机噪声（标准差为原型差异的30%，确保有足够强度）
            noise_scale = 0.5 * (diff_norm_original.mean() + 0.5)  # 基础噪声 + 自适应噪声
            random_noise = torch.randn_like(prototype_diff) * noise_scale

            # 将噪声添加到原型差异中
            prototype_diff = prototype_diff + random_noise

            # 重新计算差异范数
            diff_norm = torch.norm(prototype_diff, dim=1, keepdim=True)  # [B, 1]

            # 调试：记录差异范数
            self.debug_diff_norm = diff_norm.mean()
        else:
            # 测试时不添加噪声
            diff_norm = torch.norm(prototype_diff, dim=1, keepdim=True)

        # 自适应λ（放宽范围以适应更大的差异）
        adaptive_lambda = torch.clamp(self.counterfactual_lambda / (diff_norm + 1e-6), 0.2, 1.0)  # [B, 1]

        # 正确reshape
        prototype_diff = prototype_diff.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        adaptive_lambda = adaptive_lambda.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]

        counterfactual_features = x_pooled + adaptive_lambda * prototype_diff

        return counterfactual_features

    def compute_invariance_loss(self, attention_original, attention_counterfactual, target_class):
        """
        改进的不变性损失：Stop-Gradient + 多样性约束

        核心思想:
        1. L_inv = ||A(x) - detach(A(x_cf))||² (一致性)
        2. L_div = max(0, margin - mean(std(A(x)))) (多样性)
        3. Total = L_inv + L_div

        防止两种平凡解:
        - 坍塌到0: 被Stop-Gradient防止
        - 坍塌到均匀分布(0.5): 被多样性损失防止
        """
        # 1. 先squeeze到[B, C]
        attn_orig = attention_original.squeeze(-1).squeeze(-1)  # [B, C]
        attn_cf = attention_counterfactual.squeeze(-1).squeeze(-1)  # [B, C]

        # 2. Stop-Gradient: 阻断反事实分支的梯度
        attn_cf_detached = attn_cf.detach()

        # 3. 找出最重要的通道（top-k）- 基于原始注意力
        k = self.channel // 4  # 只约束前25%的重要通道
        _, top_indices = torch.topk(attn_orig, k, dim=1)  # [B, k]

        # 4. 只对重要通道计算不变性损失
        batch_size = attn_orig.size(0)
        inv_loss = 0
        for i in range(batch_size):
            important_channels_orig = attn_orig[i, top_indices[i]]  # [k]
            important_channels_cf = attn_cf_detached[i, top_indices[i]]  # [k]
            inv_loss += F.mse_loss(important_channels_orig, important_channels_cf)

        inv_loss = inv_loss / batch_size

        # 5. 【新增】多样性损失 - 只作用于正常分支
        diversity_loss = self.compute_diversity_penalty(attn_orig, margin=0.2)

        # 6. 根据类别频率加权
        if self.freq_weights is not None:
            class_weights = self.freq_weights[target_class]
            inv_loss = inv_loss * class_weights.mean()
            # 多样性损失也加权（尾部类别更需要多样性）
            diversity_loss = diversity_loss * class_weights.mean()

        # 调试：记录损失值和统计信息
        if self.training:
            self.debug_inv_loss = inv_loss.detach()
            with torch.no_grad():
                self.register_buffer('attn_orig_mean', attn_orig.mean(), persistent=False)
                self.register_buffer('attn_cf_mean', attn_cf.mean(), persistent=False)
                self.register_buffer('attn_orig_std', attn_orig.std(), persistent=False)

        return inv_loss, diversity_loss  # 返回两个损失

    def compute_diversity_penalty(self, attention, margin=0.2):
        """
        多样性损失：强制注意力在通道维度有足够的标准差

        基于公式: ℒ_div = max(0, margin - (1/B)∑σᵢ)
        其中 σᵢ = std(Aᵢ,c) 是第i个样本在通道维度的标准差

        核心思想:
        - 希望SE模块"有主见"：某些通道重要(接近1)，某些不重要(接近0)
        - 而不是全都一样(全是0.5)
        - 通过惩罚低标准差来实现

        Args:
            attention: [B, C] 注意力权重
            margin: 最小期望标准差（默认0.2）

        Returns:
            diversity_loss: 标量
        """
        # 1. 计算每个样本在通道维度的标准差
        std_per_sample = attention.std(dim=1)  # [B] - σᵢ = std(Aᵢ,c)

        # 2. 计算平均标准差
        mean_std = std_per_sample.mean()  # (1/B)∑σᵢ

        # 3. Margin-based loss: 如果平均标准差小于margin，就惩罚
        diversity_loss = torch.clamp(margin - mean_std, min=0.0)

        # 调试：记录统计信息
        if self.training:
            with torch.no_grad():
                self.register_buffer('diversity_std_mean', mean_std, persistent=False)
                self.register_buffer('diversity_penalty', diversity_loss, persistent=False)

        return diversity_loss

    def compute_modulation_loss(self, modulated_original, modulated_counterfactual, target_class):
        """
        调制层一致性损失：使用软Stop-Gradient

        核心思想: L = ||M(x) - (0.9*detach(M(x_cf)) + 0.1*M(x_cf))||²
        - 主要阻断梯度(90%)，但保留少量梯度(10%)
        - 让class_mod参数仍能正常学习
        - 防止调制层也坍塌
        """
        # 1. squeeze到[B, C]
        mod_orig = modulated_original.squeeze(-1).squeeze(-1)  # [B, C]
        mod_cf = modulated_counterfactual.squeeze(-1).squeeze(-1)  # [B, C]

        # 2. 软Stop-Gradient: 90%阻断 + 10%保留
        soft_stop_grad_ratio = 0.9
        mod_cf_soft_detached = (soft_stop_grad_ratio * mod_cf.detach() +
                                (1 - soft_stop_grad_ratio) * mod_cf)

        # 3. 找出最重要的通道（top-k）- 基于原始调制
        k = self.channel // 4  # 只约束前25%的重要通道
        _, top_indices = torch.topk(mod_orig, k, dim=1)  # [B, k]

        # 4. 只对重要通道计算一致性损失
        batch_size = mod_orig.size(0)
        mod_loss = 0
        for i in range(batch_size):
            important_orig = mod_orig[i, top_indices[i]]  # [k]
            important_cf = mod_cf_soft_detached[i, top_indices[i]]  # [k] - 使用软detached版本
            mod_loss += F.mse_loss(important_orig, important_cf)

        mod_loss = mod_loss / batch_size

        # 5. 根据类别频率加权（尾部类别更需要正则化）
        if self.freq_weights is not None:
            class_weights = self.freq_weights[target_class]
            mod_loss = mod_loss * class_weights.mean()

        return mod_loss

    def forward(self, x, target_class=None, return_loss=False):
        """
        前向传播
        return_loss=True: 返回 (output, invariance_loss, modulation_loss, diversity_loss)
        return_loss=False: 返回 output
        """
        x_pooled = self.avg_pool(x)  # [B, C, 1, 1]

        invariance_loss = None
        modulation_loss = None
        diversity_loss = None  # 新增

        if self.use_counterfactual:
            if self.training and target_class is not None:
                # 训练阶段
                self.update_class_prototypes(x_pooled, target_class)
                counterfactual_features = self.generate_counterfactual(
                    x_pooled, target_class, self.confusion_matrix)

                # 计算注意力
                attention_original = self.causal_attention_net(x_pooled)
                attention_counterfactual = self.causal_attention_net(counterfactual_features)

                # 注意力层一致性损失 + 多样性损失
                if return_loss:
                    invariance_loss, diversity_loss = self.compute_invariance_loss(
                        attention_original, attention_counterfactual, target_class)

                base_attention = attention_original

                # === 新增：计算反事实分支的类调制 ===
                if self.use_modulation and return_loss:
                    # 获取类别调制向量（使用原始类别标签）
                    class_mod = self.class_modulation(target_class)
                    class_mod = class_mod.view(class_mod.size(0), -1, 1, 1)

                    # 对原始和反事实注意力都进行类调制
                    modulated_original = attention_original * (1.0 + self.modulation_scale * torch.tanh(class_mod))
                    modulated_original = torch.clamp(modulated_original, 0.0, 3.0)

                    modulated_counterfactual = attention_counterfactual * (1.0 + self.modulation_scale * torch.tanh(class_mod))
                    modulated_counterfactual = torch.clamp(modulated_counterfactual, 0.0, 3.0)

                    # 调制层一致性损失
                    modulation_loss = self.compute_modulation_loss(
                        modulated_original, modulated_counterfactual, target_class)
            else:
                # 测试阶段
                base_attention = self.causal_attention_net(x_pooled)
        else:
            base_attention = self.fc(x_pooled)

        # 类别感知调制（用于最终输出）
        if self.use_modulation:
            if self.class_agnostic:
                class_mod = self.class_modulation.view(1, -1, 1, 1)
                modulated_attention = base_attention * (1.0 + self.modulation_scale * torch.tanh(class_mod))
                modulated_attention = torch.clamp(modulated_attention, 0.0, 3.0)
                output = x * modulated_attention
            elif target_class is not None:
                class_mod = self.class_modulation(target_class)
                class_mod = class_mod.view(class_mod.size(0), -1, 1, 1)

                modulated_attention = base_attention * (1.0 + self.modulation_scale * torch.tanh(class_mod))
                modulated_attention = torch.clamp(modulated_attention, 0.0, 3.0)
                output = x * modulated_attention
            else:
                output = x * base_attention
        else:
            output = x * base_attention

        if return_loss:
            return output, invariance_loss, modulation_loss, diversity_loss
        else:
            return output



class BasicBlockWithAttention(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A',
                 use_class_attention=False, num_classes=100,
                 use_modulation=True, class_agnostic=False,
                 use_counterfactual=True):
        super(BasicBlockWithAttention, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.use_class_attention = use_class_attention
        if use_class_attention:
            self.attention = CounterfactualClassAwareSELayer(
                planes, reduction=16, num_classes=num_classes,
                use_modulation=use_modulation,
                class_agnostic=class_agnostic,
                use_counterfactual=use_counterfactual)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                self.shortcut = LambdaLayer(lambda x:
                    F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4),
                          "constant", 0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes,
                             kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x, target_class=None, return_loss=False):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        invariance_loss = None
        modulation_loss = None
        diversity_loss = None  # 新增

        if self.use_class_attention:
            if return_loss:
                out, inv_loss, mod_loss, div_loss = self.attention(out, target_class, return_loss=True)
                if inv_loss is not None:
                    invariance_loss = inv_loss
                if mod_loss is not None:
                    modulation_loss = mod_loss
                if div_loss is not None:
                    diversity_loss = div_loss
            else:
                out = self.attention(out, target_class, return_loss=False)

        out += self.shortcut(x)
        out = F.relu(out)

        if return_loss:
            return out, invariance_loss, modulation_loss, diversity_loss
        else:
            return out




class ResNet_s(nn.Module):

    def __init__(self, block, num_blocks, num_classes=10, use_norm=False,
                 use_class_attention=False, class_frequencies=None,
                 use_modulation=True, class_agnostic=False, use_counterfactual=True,
                 use_auxiliary_head=False):
        super(ResNet_s, self).__init__()
        self.in_planes = 16
        self.use_class_attention = use_class_attention
        self.num_classes = num_classes
        self.use_modulation = use_modulation
        self.class_agnostic = class_agnostic
        self.use_counterfactual = use_counterfactual
        self.use_auxiliary_head = use_auxiliary_head

        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 辅助分类头（用于测试时预测top-k候选类别）
        if use_auxiliary_head:
            self.auxiliary_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, num_classes)
            )

        # 恢复正常的 layer1
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)

        # 真正把注意力加给 layer3！
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2,
                                       use_class_attention=use_class_attention,
                                       class_frequencies=class_frequencies,
                                       use_modulation=use_modulation,
                                       class_agnostic=class_agnostic,
                                       use_counterfactual=use_counterfactual)

        if use_norm:
            self.linear = NormedLinear(64, num_classes)
        else:
            self.linear = nn.Linear(64, num_classes)
        self.apply(_weights_init)
#=============================================1.14针对完善辅助分类头新增===================================================
        if class_frequencies is not None:
            # 计算先验概率 P(y) = count_y / total_count
            prior = np.array(class_frequencies) / np.sum(class_frequencies)
            # 计算 log(P(y))
            # 使用 register_buffer 确保它会随模型移动到 GPU，也会随模型保存，但不是可训练参数
            self.register_buffer('log_prior', torch.tensor(np.log(prior + 1e-8)).float())
        else:
            self.log_prior = None
#=======================================================================================================================
    def _make_layer(self, block, planes, num_blocks, stride,
                    use_class_attention=False, class_frequencies=None,
                    use_modulation=True, class_agnostic=False, use_counterfactual=True):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for i, stride in enumerate(strides):
            # 仅在第一层的第一个block使用类别注意力
            use_attention = use_class_attention and i in [0,1,2,3,4]
            if block == BasicBlockWithAttention:
                layers.append(block(self.in_planes, planes, stride,
                                    use_class_attention=use_attention,
                                    num_classes=self.num_classes,
                                    use_modulation=use_modulation,
                                    class_agnostic=class_agnostic,
                                    use_counterfactual=use_counterfactual))
            else:
                layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion

        return nn.Sequential(*layers)

    def forward(self, x, target_class=None, return_loss=False, use_topk_inference=False, k=10, tau_aux=0.0, tau_main=0.5):
        """
        前向传播

        Args:
            x: 输入图像 [B, 3, 32, 32]
            target_class: 目标类别（训练时使用）
            return_loss: 是否返回不变性损失、调制损失和多样性损失
            use_topk_inference: 是否使用top-k推理（测试时）
            k: top-k的k值
            tau_aux: 辅助头去偏参数（默认0.0）
            tau_main: 主头去偏参数（默认0.5）
        """
        out = F.relu(self.bn1(self.conv1(x)))

        # 测试时使用辅助分类头进行top-k推理
        if use_topk_inference and self.use_auxiliary_head and not self.training:
            return self._topk_inference(out, k, tau_aux=tau_aux, tau_main=tau_main)

        invariance_loss = None
        modulation_loss = None
        diversity_loss = None  # 新增

        # Layer1和Layer2正常前向传播（不使用注意力）
        out = self.layer1(out)
        out = self.layer2(out)

        # Layer3使用反事实注意力机制
        # 在循环前先初始化为 0 或 Tensor(0.0)
        device = out.device
        invariance_loss = torch.tensor(0.0, device=device)
        modulation_loss = torch.tensor(0.0, device=device)
        diversity_loss = torch.tensor(0.0, device=device)

        if self.use_class_attention:
            for i, layer in enumerate(self.layer3):
                if hasattr(layer, 'use_class_attention') and layer.use_class_attention:
                    if return_loss:
                        out, inv, mod, div = layer(out, target_class, return_loss=True)
                        # 使用累加
                        if inv is not None: invariance_loss += inv
                        if mod is not None: modulation_loss += mod
                        if div is not None: diversity_loss += div
                    else:
                        out = layer(out, target_class, return_loss=False)
                else:
                    out = layer(out)
        else:
            out = self.layer3(out)
        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)

        if return_loss:
            return out, invariance_loss, modulation_loss, diversity_loss
        else:
            return out

        # 修改函数签名，增加 tau_aux 和 tau_main 参数
    def _topk_inference(self, early_features, k=20, tau_aux=0.0, tau_main=0.5):
        batch_size = early_features.size(0)
        device = early_features.device
        # 1. 辅助头推理 (使用传入的 tau_aux)
        aux_logits = self.auxiliary_head(early_features)

        if hasattr(self, 'log_prior') and self.log_prior is not None:
            aux_logits = aux_logits - tau_aux * self.log_prior

        aux_probs = F.softmax(aux_logits, dim=1)
        topk_probs, topk_classes = torch.topk(aux_probs, k, dim=1)
        # 2. 主网络并行推理 (保持不变)
        expanded_features = early_features.unsqueeze(1).expand(-1, k, -1, -1, -1)
        expanded_features = expanded_features.reshape(batch_size * k, 16, 32, 32)
        expanded_classes = topk_classes.reshape(batch_size * k)

        out = expanded_features
        out = self.layer1(out)
        out = self.layer2(out)

        for i, layer in enumerate(self.layer3):
            if hasattr(layer, 'use_class_attention') and layer.use_class_attention:
                out = layer(out, expanded_classes, return_loss=False)
            else:
                out = layer(out)

        out = F.avg_pool2d(out, out.size()[3])
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        # 尺度缩放
        out = out * 30.0
        out = out.view(batch_size, k, self.num_classes)
        # 3. 决赛去偏 (使用传入的 tau_main)
        if hasattr(self, 'log_prior') and self.log_prior is not None:
                # 使用传入的参数
            out = out - tau_main * self.log_prior.view(1, 1, -1)

        probs = F.softmax(out, dim=2)
        max_probs, _ = probs.max(dim=2)
        best_candidate_indices = max_probs.argmax(dim=1)

        batch_indices = torch.arange(batch_size, device=device)
        final_output = out[batch_indices, best_candidate_indices]

        return final_output

def resnet32(num_classes=10, use_norm=False, use_class_attention=False,
             class_frequencies=None, use_modulation=True,
             class_agnostic=False, use_counterfactual=True,
             use_auxiliary_head=False):
    return ResNet_s(
        BasicBlockWithAttention if use_class_attention else BasicBlock,
        [5, 5, 5],
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=use_class_attention,
        class_frequencies=class_frequencies,
        use_modulation=use_modulation,
        class_agnostic=class_agnostic,
        use_counterfactual=use_counterfactual,
        use_auxiliary_head=use_auxiliary_head)



# 保持原有的BasicBlock类用于第一阶段训练
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                """
                For CIFAR10 ResNet paper uses option A.
                """
                self.shortcut = LambdaLayer(lambda x:
                                            F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4), "constant",
                                                  0))
            elif option == 'B':
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(self.expansion * planes)
                )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out





def resnet20():
    return ResNet_s(BasicBlock, [3, 3, 3])

def resnet44():
    return ResNet_s(BasicBlock, [7, 7, 7])


def resnet56():
    return ResNet_s(BasicBlock, [9, 9, 9])


def resnet110():
    return ResNet_s(BasicBlock, [18, 18, 18])


def resnet1202():
    return ResNet_s(BasicBlock, [200, 200, 200])


def test(net):
    import numpy as np
    total_params = 0

    for x in filter(lambda p: p.requires_grad, net.parameters()):
        total_params += np.prod(x.data.numpy().shape)
    print("Total number of params", total_params)
    print("Total layers", len(list(filter(lambda p: p.requires_grad and len(p.data.size())>1, net.parameters()))))


if __name__ == "__main__":
    for net_name in __all__:
        if net_name.startswith('resnet'):
            print(net_name)
            test(globals()[net_name]())
            print()