"""
ImageNet-LT Dataset Loader for Stage 2 Training

支持:
- ImageNet-LT训练集和测试集
- 标准数据增强（与GLMC原始方法一致）
- 类别频率统计
"""

import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image, ImageFilter
import random


class GaussianBlur(object):
    """
    Gaussian blur augmentation in SimCLR https://arxiv.org/abs/2002.05709
    来自GLMC原始方法
    """
    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


class ImageNetLT(Dataset):
    """
    ImageNet-LT数据集
    
    Args:
        root: ImageNet数据根目录
        txt: 索引文件路径（包含图像路径和标签）
        transform: 数据增强
        train: 是否为训练集
    """

    def __init__(self, root, txt, transform=None, train=True):
        self.img_path = []
        self.labels = []
        self.transform = transform
        self.num_classes = 1000
        self.train = train
        self.root = root
        
        # 读取索引文件
        with open(txt) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    self.img_path.append(os.path.join(root, parts[0]))
                    self.labels.append(int(parts[1]))
        
        # 统计每个类别的样本数
        self.class_data = [[] for _ in range(self.num_classes)]
        for i in range(len(self.labels)):
            y = self.labels[i]
            self.class_data[y].append(i)
        
        self.cls_num_list = [len(self.class_data[i]) for i in range(self.num_classes)]
        
        print(f"ImageNet-LT {'Train' if train else 'Test'} Dataset:")
        print(f"  Total samples: {len(self.labels)}")
        print(f"  Number of classes: {self.num_classes}")
        print(f"  Max samples per class: {max(self.cls_num_list)}")
        print(f"  Min samples per class: {min(self.cls_num_list)}")
        print(f"  Imbalance ratio: {max(self.cls_num_list) / min(self.cls_num_list):.2f}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        """
        获取单个样本 (采用CUDA_LTR的错误处理策略)
        
        Returns:
            image: 图像张量
            label: 类别标签
        """
        path = self.img_path[index]
        label = self.labels[index]
        
        try:
            with open(path, 'rb') as f:
                sample = Image.open(f).convert('RGB')
        except (FileNotFoundError, OSError, IOError) as e:
            print(f"Warning: Image not found, skipping: {path}")
            # 尝试找到一个有效的图像作为替代
            for retry_idx in range(len(self.img_path)):
                if retry_idx == index:
                    continue
                try:
                    retry_path = self.img_path[retry_idx]
                    with open(retry_path, 'rb') as f:
                        sample = Image.open(f).convert('RGB')
                    # 成功加载替代图像，保持原标签不变
                    break
                except:
                    continue
            else:
                # 如果所有图像都失败，创建一个黑色图像
                print(f"Warning: All images failed, creating black image for index {index}")
                sample = Image.new('RGB', (224, 224), (0, 0, 0))
        
        # 应用数据增强
        if self.transform is not None:
            sample = self.transform(sample)
        
        return sample, label

    def get_cls_num_list(self):
        """返回每个类别的样本数列表"""
        return self.cls_num_list


def get_imagenet_transforms(train=True, input_size=224):
    """
    获取ImageNet数据增强（与GLMC原始方法完全一致）
    
    Args:
        train: 是否为训练集
        input_size: 输入图像大小
    
    Returns:
        transform: torchvision transforms
    """
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    
    if train:
        # 训练集数据增强（与GLMC原始方法完全一致）
        augmentation_sim = [
            transforms.RandomResizedCrop(input_size),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.0)  # hue=0.0，与GLMC一致
            ], p=1.0),
            transforms.RandomGrayscale(p=0.2),  # 添加灰度化
            transforms.RandomApply([GaussianBlur([.1, 2.])], p=0.5),  # 添加高斯模糊
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ]
        transform = transforms.Compose(augmentation_sim)
    else:
        # 验证集数据增强（与GLMC原始方法完全一致）
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(),
            normalize
        ])
    
    return transform


if __name__ == '__main__':
    # 测试数据加载器
    print("="*80)
    print("测试 ImageNet-LT 数据加载器")
    print("="*80)
    
    # 配置路径
    root = "/home/xiejiangna/code_exercise/Balanced-Contrastive-Learning-main/data_imagenet/imageNet1K/"
    train_txt = "./data_txt/ImageNet_LT_train.txt"
    test_txt = "./data_txt/ImageNet_LT_test.txt"
    
    # 创建数据集
    print("\n加载训练集...")
    train_dataset = ImageNetLT(
        root=root,
        txt=train_txt,
        transform=get_imagenet_transforms(train=True),
        train=True
    )
    
    print("\n加载测试集...")
    test_dataset = ImageNetLT(
        root=root,
        txt=test_txt,
        transform=get_imagenet_transforms(train=False),
        train=False
    )
    
    # 测试数据加载
    print("\n测试数据加载...")
    img, label = train_dataset[0]
    print(f"训练样本: 图像shape={img.shape}, 标签={label}")
    
    img, label = test_dataset[0]
    print(f"测试样本: 图像shape={img.shape}, 标签={label}")
    
    # 创建DataLoader
    print("\n创建DataLoader...")
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    # 测试一个batch
    print("\n测试batch加载...")
    for images, labels in train_loader:
        print(f"Batch: images={images.shape}, labels={labels.shape}")
        print(f"标签范围: {labels.min().item()} - {labels.max().item()}")
        break
    
    print("\n" + "="*80)
    print("数据加载器测试通过！")
    print("="*80)