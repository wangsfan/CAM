"""
iNaturalist2018 Dataset for Long-Tailed Recognition
Based on ImageNetLT implementation
"""

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms


class iNaturalist18(Dataset):
    """iNaturalist2018 Dataset - 8142 classes"""
    num_classes = 8142

    def __init__(self, root, txt, transform=None, train=True):
        """
        Args:
            root: 数据根目录 (e.g., '/home/six_Tela_Byte_Disk/dataSet/iNaturalist2018/')
            txt: txt文件路径 (e.g., './data_txt/iNaturalist18_train.txt')
            transform: 数据增强
            train: 是否为训练集
        """
        self.img_path = []
        self.targets = []
        self.labels = []  # 为了兼容WeightedRandomSampler
        self.transform = transform
        self.train = train
        
        # 读取txt文件
        with open(txt) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.img_path.append(os.path.join(root, parts[0]))
                    label = int(parts[1])
                    self.targets.append(label)
                    self.labels.append(label)
        
        print(f"Loaded {len(self.targets)} images from {txt}")
        
        # 计算每个类别的样本数
        self.cls_num_list = [0] * self.num_classes
        for label in self.targets:
            self.cls_num_list[label] += 1
        
        # 统计信息
        non_zero_classes = sum(1 for count in self.cls_num_list if count > 0)
        max_count = max(self.cls_num_list)
        min_count = min(count for count in self.cls_num_list if count > 0)
        
        print(f"Dataset statistics:")
        print(f"  Total classes: {self.num_classes}")
        print(f"  Non-zero classes: {non_zero_classes}")
        print(f"  Max samples per class: {max_count}")
        print(f"  Min samples per class: {min_count}")
        print(f"  Imbalance ratio: {max_count / min_count:.2f}")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        path = self.img_path[index]
        target = self.targets[index]

        try:
            with open(path, 'rb') as f:
                sample = Image.open(f).convert('RGB')
            
            if self.transform is not None:
                sample = self.transform(sample)
            
            return sample, target
        
        except (FileNotFoundError, OSError) as e:
            # 如果文件缺失,随机返回同类别的另一个样本
            print(f"Warning: File not found: {path}, trying another sample from the same class...")
            
            # 找到同类别的其他样本
            same_class_indices = [i for i, t in enumerate(self.targets) if t == target and i != index]
            
            if same_class_indices:
                import random
                new_index = random.choice(same_class_indices)
                return self.__getitem__(new_index)
            else:
                # 如果没有同类别样本,返回第一个可用样本
                print(f"Warning: No other samples for class {target}, using first available sample")
                return self.__getitem__(0)
    
    def get_cls_num_list(self):
        """返回每个类别的样本数列表"""
        return self.cls_num_list


def get_inaturalist_transforms(train=True, input_size=224):
    """
    获取iNaturalist2018的数据增强
    与ImageNet-LT使用相同的增强策略
    """
    if train:
        transform = transforms.Compose([
            transforms.RandomResizedCrop(input_size, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.466, 0.471, 0.380], 
                               std=[0.195, 0.194, 0.192])  # iNaturalist统计值
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize(int(input_size / 0.875)),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.466, 0.471, 0.380],
                               std=[0.195, 0.194, 0.192])
        ])
    
    return transform


if __name__ == '__main__':
    # 测试数据加载
    root = '/home/six_Tela_Byte_Disk/dataSet/iNaturalist2018/'
    train_txt = './data_txt/iNaturalist18_train.txt'
    
    transform = get_inaturalist_transforms(train=True)
    dataset = iNaturalist18(root=root, txt=train_txt, transform=transform, train=True)
    
    print(f"\nDataset size: {len(dataset)}")
    print(f"First sample shape: {dataset[0][0].shape}")
    print(f"First sample label: {dataset[0][1]}")