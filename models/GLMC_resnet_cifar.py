'''
ResNet for CIFAR with GLMC-compatible width (base_width=64, 256-dim features)
Integrated with Counterfactual Class-Aware Attention for Stage 2 finetuning

This model is compatible with GLMC's checkpoint (256-dim features in Layer3)
'''

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from torch.nn import Parameter
import numpy as np

# Import the counterfactual attention module from original resnet_cifar
import sys
import os
sys.path.append(os.path.dirname(__file__))
from resnet_cifar import (
    CounterfactualClassAwareSELayer, 
    NormedLinear, 
    LambdaLayer,
    _weights_init
)


class BasicBlock_GLMC(nn.Module):
    """Basic Block for GLMC-compatible ResNet (wider network)"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A'):
        super(BasicBlock_GLMC, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            if option == 'A':
                self.shortcut = LambdaLayer(lambda x:
                    F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, planes // 4, planes // 4), "constant", 0))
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


class BasicBlockWithAttention_GLMC(nn.Module):
    """Basic Block with Counterfactual Attention for GLMC"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, option='A',
                 use_class_attention=False, num_classes=100,
                 use_modulation=True, class_agnostic=False,
                 use_counterfactual=True):
        super(BasicBlockWithAttention_GLMC, self).__init__()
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
        diversity_loss = None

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


class ResNet_GLMC(nn.Module):
    """
    ResNet for CIFAR with GLMC-compatible width
    
    Key differences from standard ResNet:
    - base_width=64 (4x wider than standard 16)
    - Layer3 output: 256 channels (vs standard 64)
    - Compatible with GLMC's checkpoint
    """

    def __init__(self, block, num_blocks, num_classes=10, use_norm=False,
                 use_class_attention=False, class_frequencies=None,
                 use_modulation=True, class_agnostic=False, use_counterfactual=True,
                 use_auxiliary_head=False, base_width=64):
        super(ResNet_GLMC, self).__init__()
        self.in_planes = base_width
        self.use_class_attention = use_class_attention
        self.num_classes = num_classes
        self.use_modulation = use_modulation
        self.class_agnostic = class_agnostic
        self.use_counterfactual = use_counterfactual
        self.use_auxiliary_head = use_auxiliary_head
        self.base_width = base_width

        self.conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)

        # Auxiliary head for top-k inference (using early features)
        if use_auxiliary_head:
            self.auxiliary_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(base_width, num_classes)
            )

        # Build layers with configurable width
        self.layer1 = self._make_layer(block, base_width * 1, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, base_width * 2, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, base_width * 4, num_blocks[2], stride=2,
                                       use_class_attention=use_class_attention,
                                       class_frequencies=class_frequencies,
                                       use_modulation=use_modulation,
                                       class_agnostic=class_agnostic,
                                       use_counterfactual=use_counterfactual)

        final_dim = base_width * 4
        if use_norm:
            self.linear = NormedLinear(final_dim, num_classes)
        else:
            self.linear = nn.Linear(final_dim, num_classes)
        
        self.apply(_weights_init)
        
        # Register log_prior for logits adjustment
        if class_frequencies is not None:
            prior = np.array(class_frequencies) / np.sum(class_frequencies)
            self.register_buffer('log_prior', torch.tensor(np.log(prior + 1e-8)).float())
        else:
            self.log_prior = None

    def _make_layer(self, block, planes, num_blocks, stride,
                    use_class_attention=False, class_frequencies=None,
                    use_modulation=True, class_agnostic=False, use_counterfactual=True):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for i, stride in enumerate(strides):
            # Only use attention in the last 2 blocks of layer3
            use_attention = use_class_attention and i in [2, 3]
            if block == BasicBlockWithAttention_GLMC:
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
        Forward pass with optional top-k inference
        
        Args:
            x: input images [B, 3, 32, 32]
            target_class: target labels (for training)
            return_loss: whether to return auxiliary losses
            use_topk_inference: whether to use top-k inference (for testing)
            k: number of top-k candidates
            tau_aux: auxiliary head debiasing parameter
            tau_main: main head debiasing parameter
        """
        out = F.relu(self.bn1(self.conv1(x)))

        # Top-k inference for testing
        if use_topk_inference and self.use_auxiliary_head and not self.training:
            return self._topk_inference(out, k, tau_aux=tau_aux, tau_main=tau_main)

        invariance_loss = torch.tensor(0.0).cuda()
        modulation_loss = torch.tensor(0.0).cuda()
        diversity_loss = torch.tensor(0.0).cuda()

        # Layer1 and Layer2 (no attention)
        out = self.layer1(out)
        out = self.layer2(out)

        # Layer3 with counterfactual attention
        if self.use_class_attention:
            for i, layer in enumerate(self.layer3):
                if hasattr(layer, 'use_class_attention') and layer.use_class_attention:
                    if return_loss:
                        out, inv, mod, div = layer(out, target_class, return_loss=True)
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

    def _topk_inference(self, early_features, k=20, tau_aux=0.0, tau_main=0.5):
        """Top-K inference with auxiliary head"""
        batch_size = early_features.size(0)
        device = early_features.device
        
        # 1. Auxiliary head prediction
        aux_logits = self.auxiliary_head(early_features)
        if hasattr(self, 'log_prior') and self.log_prior is not None:
            aux_logits = aux_logits - tau_aux * self.log_prior
        
        aux_probs = F.softmax(aux_logits, dim=1)
        topk_probs, topk_classes = torch.topk(aux_probs, k, dim=1)
        
        # 2. Parallel inference for top-k candidates
        expanded_features = early_features.unsqueeze(1).expand(-1, k, -1, -1, -1)
        expanded_features = expanded_features.reshape(batch_size * k, self.base_width, 32, 32)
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
        out = out * 30.0  # Scale
        out = out.view(batch_size, k, self.num_classes)
        
        # 3. Final debiasing
        if hasattr(self, 'log_prior') and self.log_prior is not None:
            out = out - tau_main * self.log_prior.view(1, 1, -1)
        
        probs = F.softmax(out, dim=2)
        max_probs, _ = probs.max(dim=2)
        best_candidate_indices = max_probs.argmax(dim=1)
        
        batch_indices = torch.arange(batch_size, device=device)
        final_output = out[batch_indices, best_candidate_indices]
        
        return final_output


def resnet32_glmc(num_classes=10, use_norm=False, use_class_attention=False,
                  class_frequencies=None, use_modulation=True,
                  class_agnostic=False, use_counterfactual=True,
                  use_auxiliary_head=False, base_width=64):
    """
    ResNet-32 with GLMC-compatible width
    
    Args:
        base_width: 64 for GLMC compatibility (256-dim features in Layer3)
                   16 for standard ResNet (64-dim features in Layer3)
    """
    return ResNet_GLMC(
        BasicBlockWithAttention_GLMC if use_class_attention else BasicBlock_GLMC,
        [5, 5, 5],
        num_classes=num_classes,
        use_norm=use_norm,
        use_class_attention=use_class_attention,
        class_frequencies=class_frequencies,
        use_modulation=use_modulation,
        class_agnostic=class_agnostic,
        use_counterfactual=use_counterfactual,
        use_auxiliary_head=use_auxiliary_head,
        base_width=base_width)