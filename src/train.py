import time
import torch
from torch import nn
from torchvision.datasets import FashionMNIST, ImageFolder
from torchvision import transforms
import torch.utils.data as Data
from model import LeNet, AlexNet, VGGNet, GoogLeNet, Residual, ResNet18
import copy
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np
from PIL import Image
import json

from args import get_args


def compute_mean_std(data_dir):
    """计算数据集的均值和标准差，结果缓存到 data_dir 下的 dataset_stats.json"""
    STATS_CACHE_FILE = os.path.join(data_dir, 'dataset_stats.json')

    # 尝试从 JSON 文件加载缓存
    if os.path.exists(STATS_CACHE_FILE):
        try:
            with open(STATS_CACHE_FILE, 'r') as f:
                cache = json.load(f)
            print(f"从缓存加载数据集统计信息：{data_dir}")
            return cache['mean'], cache['std']
        except Exception as e:
            print(f"读取缓存文件失败：{e}，重新计算")

    print(f"计算数据集统计信息：{data_dir}")
    total_pixels = 0
    sum_normalized_pixel_values = np.zeros(3)

    for root, dirs, files in os.walk(data_dir):
        for filename in files:
            if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_path = os.path.join(root, filename)
                try:
                    image = Image.open(image_path).convert('RGB')
                    image_array = np.array(image)
                    normalized_image_array = image_array / 255.0
                    total_pixels += normalized_image_array.size
                    sum_normalized_pixel_values += np.sum(normalized_image_array, axis=(0, 1))
                except Exception as e:
                    print(f"读取图片 {image_path} 失败：{e}")
                    continue

    mean = sum_normalized_pixel_values / total_pixels

    sum_squared_diff = np.zeros(3)
    for root, dirs, files in os.walk(data_dir):
        for filename in files:
            if filename.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                image_path = os.path.join(root, filename)
                try:
                    image = Image.open(image_path).convert('RGB')
                    image_array = np.array(image)
                    normalized_image_array = image_array / 255.0
                    diff = (normalized_image_array - mean) ** 2
                    sum_squared_diff += np.sum(diff, axis=(0, 1))
                except Exception as e:
                    print(f"读取图片 {image_path} 失败：{e}")
                    continue

    variance = sum_squared_diff / total_pixels
    std = np.sqrt(variance)

    mean_list = mean.tolist()
    std_list = std.tolist()

    print(f"数据集均值：{mean_list}")
    print(f"数据集标准差：{std_list}")

    # 保存到缓存文件
    cache_data = {'mean': mean_list, 'std': std_list}
    try:
        with open(STATS_CACHE_FILE, 'w') as f:
            json.dump(cache_data, f, indent=2)
        print(f"统计信息已保存到：{STATS_CACHE_FILE}")
    except Exception as e:
        print(f"保存缓存文件失败：{e}")

    return mean_list, std_list


def load_data(photo_size, batch_size, data_dir=None, mode='train'):
    """加载数据集

    Args:
        photo_size: 图像大小
        batch_size: 批次大小
        data_dir: 本地数据集路径，为 None 时使用 FashionMNIST
        mode: 'train' 加载训练 + 验证集，'test' 加载测试集（最后 10%）

    Returns:
        mode='train': train_dataloader, val_dataloader
        mode='test': test_dataloader (固定的最后 10% 数据)
    """
    # 设置随机种子保证划分确定性
    generator = torch.Generator().manual_seed(42)

    if mode == 'test':
        # 测试模式：加载数据集并返回最后 10%
        if data_dir is not None:
            # 加载本地数据集
            mean, std = compute_mean_std(data_dir)
            normalize = transforms.Normalize(mean, std)
            data_transform = transforms.Compose([
                transforms.Resize((photo_size, photo_size)),
                transforms.ToTensor(),
                normalize
            ])
            raw_data = ImageFolder(root=data_dir, transform=data_transform)

            # 取最后 10% 作为测试集（确定性划分）
            test_size = round(0.1 * len(raw_data))
            train_val_size = len(raw_data) - test_size
            _, test_data = Data.random_split(raw_data, [train_val_size, test_size], generator=generator)

            test_dataloader = Data.DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False, num_workers=8)
            print(f"加载本地测试数据集（最后 10%）：{len(test_data)} 张图片")
            return test_dataloader
        else:
            # FashionMNIST: 直接使用 train=False 的测试集
            test_data = FashionMNIST(
                root='../data',
                train=False,
                transform=transforms.Compose([transforms.Resize(size=photo_size), transforms.ToTensor()]),
                download=True,
            )
            test_dataloader = Data.DataLoader(dataset=test_data, batch_size=batch_size, shuffle=False, num_workers=8)
            print(f"加载 FashionMNIST 测试集：{len(test_data)} 张图片")
            return test_dataloader

    # 训练模式：返回训练集和验证集（前 90%）
    if data_dir is not None:
        # 计算数据集的均值和标准差
        mean, std = compute_mean_std(data_dir)
        normalize = transforms.Normalize(mean, std)

        # 定义数据集处理方法
        data_transform = transforms.Compose([
            transforms.Resize((photo_size, photo_size)),
            transforms.ToTensor(),
            normalize
        ])

        # 加载数据集
        raw_data = ImageFolder(root=data_dir, transform=data_transform)

        # 第一次划分：90% train+val, 10% test（确定性划分）
        train_val_size = round(0.9 * len(raw_data))
        test_size = len(raw_data) - train_val_size
        train_val_data, _ = Data.random_split(raw_data, [train_val_size, test_size], generator=generator)

        # 第二次划分：train_val 中 80% train, 20% val（确定性划分）
        train_size = round(0.8 * len(train_val_data))
        val_size = len(train_val_data) - train_size
        train_data, val_data = Data.random_split(train_val_data, [train_size, val_size], generator=generator)

        print(f"数据集划分：训练集 {len(train_data)} ({len(train_data)/len(raw_data)*100:.1f}%), "
              f"验证集 {len(val_data)} ({len(val_data)/len(raw_data)*100:.1f}%)")

        train_dataloader = Data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, num_workers=8)
        val_dataloader = Data.DataLoader(dataset=val_data, batch_size=batch_size, shuffle=True, num_workers=8)

        return train_dataloader, val_dataloader
    else:
        # FashionMNIST: 直接使用 train=True 的训练集，再划分为训练和验证
        train_data_raw = FashionMNIST(
            root='../data',
            train=True,
            transform=transforms.Compose([transforms.Resize(size=photo_size), transforms.ToTensor()]),
            download=True,
        )

        # 划分为训练集和验证集（确定性划分）
        train_data, val_data = Data.random_split(
            train_data_raw,
            [round(0.8 * len(train_data_raw)), round(0.2 * len(train_data_raw))],
            generator=generator
        )
        train_dataloader = Data.DataLoader(dataset=train_data, batch_size=batch_size, shuffle=True, num_workers=8)
        val_dataloader = Data.DataLoader(dataset=val_data, batch_size=batch_size, shuffle=True, num_workers=8)

        return train_dataloader, val_dataloader


def train(model: nn.Module, train_data_loader, val_data_loader, num_epochs, data_dir=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    critertion: nn.CrossEntropyLoss = nn.CrossEntropyLoss()
    model = model.to(device)
    best_model_wts = copy.deepcopy(model.state_dict())
    best_accurate = 0.0
    train_loss_all = []
    val_loss_all = []
    train_accurate_all = []
    val_accurate_all = []

    since = time.time()
    for epoch in range(num_epochs):
        print(f'Epoch {epoch} / {num_epochs - 1}')
        train_loss = 0.0
        train_correct = 0
        val_loss = 0.0
        val_correct = 0
        train_num = 0
        val_num = 0
        for step, (b_x, b_y) in enumerate(train_data_loader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.train()
            output = model(b_x)
            pre_label = torch.argmax(output, dim=1)
            loss = critertion(output, b_y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * b_x.size(0)
            train_correct += torch.sum(pre_label == b_y.data)
            train_num += b_x.size(0)

        for step, (b_x, b_y) in enumerate(val_data_loader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            model.eval()
            output = model(b_x)
            pre_label = torch.argmax(output, dim=1)
            loss = critertion(output, b_y)
            val_loss += loss.item() * b_x.size(0)
            val_correct += torch.sum(pre_label == b_y.data)
            val_num += b_x.size(0)

        train_loss_all.append(train_loss / train_num)
        train_accurate_all.append(train_correct.double().item() / train_num)

        val_loss_all.append(val_loss / val_num)
        val_accurate_all.append(val_correct.double().item() / val_num)

        print(f'{epoch} train loss {train_loss_all[-1]:.4f} train accurate {train_accurate_all[-1]:.4f}')
        print(f'{epoch} val loss {val_loss_all[-1]:.4f} val accurate {val_accurate_all[-1]:.4f}')

        if val_accurate_all[-1] > best_accurate:
            best_accurate = val_accurate_all[-1]
            best_model_wts = copy.deepcopy(model.state_dict())

        print(f'{epoch} 训练与验证耗时{time.time() - since:.3f}s')
        since = time.time()

    model.load_state_dict(best_model_wts)
    model_name = model.__class__.__name__
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # 根据数据路径生成数据集名称
    if data_dir is not None:
        dataset_name = os.path.basename(os.path.normpath(data_dir))
    else:
        dataset_name = 'FashionMNIST'
    model_filename = f'{model_name}_{dataset_name}_best.pth'
    torch.save(best_model_wts, os.path.join(BASE_DIR, model_filename))
    print(f'模型已保存至：{os.path.join(BASE_DIR, model_filename)}')

    train_process = pd.DataFrame(
        data={
            'epoch': range(num_epochs),
            'train_loss_all': train_loss_all,
            'val_loss_all': val_loss_all,
            'train_acc_all': train_accurate_all,
            'val_acc_all': val_accurate_all,
        }
    )

    return train_process


def matplot_acc_loss(train_process):
    # 显示每一次迭代后的训练集和验证集的损失函数和准确率
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_process['epoch'], train_process.train_loss_all, 'ro-', label='Train loss')
    plt.plot(train_process['epoch'], train_process.val_loss_all, 'bs-', label='Val loss')
    plt.legend()
    plt.xlabel('epoch')
    plt.ylabel('Loss')
    plt.subplot(1, 2, 2)
    plt.plot(train_process['epoch'], train_process.train_acc_all, 'ro-', label='Train acc')
    plt.plot(train_process['epoch'], train_process.val_acc_all, 'bs-', label='Val acc')
    plt.xlabel('epoch')
    plt.ylabel('acc')
    plt.legend()
    plt.show()


def test(model, test_data_loader):
    """在测试集上评估模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    test_corrects = 0.0
    test_num = 0

    with torch.no_grad():
        for step, (b_x, b_y) in enumerate(test_data_loader):
            b_x = b_x.to(device)
            b_y = b_y.to(device)
            output = model(b_x)
            pre_label = torch.argmax(output, dim=1)
            test_corrects += torch.sum(pre_label == b_y.data)
            test_num += b_x.size(0)

    test_acc = test_corrects.double().item() / test_num
    print(f'测试集准确率：{test_acc:.4f}')
    return test_acc


if __name__ == '__main__':
    args = get_args()

    # 根据 mode 参数决定运行训练还是测试
    if args.mode == 'train':
        # 训练模式
        if args.model == 'LeNet':
            model = LeNet()
        elif args.model == 'AlexNet':
            model = AlexNet()
        elif args.model == 'VGGNet':
            model = VGGNet()
        elif args.model == 'GoogLeNet':
            # 如果使用本地数据集（RGB 3 通道），则设置 in_channels=3
            if args.data_dir:
                model = GoogLeNet(in_channels=3)
            else:
                model = GoogLeNet()
        elif args.model == 'ResNet18':
            model = ResNet18(Residual)
        else:
            print(f'No model {args.model}')
            exit(0)

        # 如果指定了 data_dir，则使用本地数据集；否则使用默认路径
        if args.data_dir:
            data_path = args.data_dir
            print(f"使用本地数据集：{data_path}")
        else:
            data_path = None
            print("使用 FashionMNIST 数据集")

        train_data, val_data = load_data(args.photo_size, args.batch_size, data_path, mode='train')
        train_process = train(model, train_data, val_data, num_epochs=20, data_dir=data_path)
        matplot_acc_loss(train_process)

    elif args.mode == 'test':
        # 测试模式
        if args.model == 'LeNet':
            model = LeNet()
        elif args.model == 'AlexNet':
            model = AlexNet()
        elif args.model == 'VGGNet':
            model = VGGNet()
        elif args.model == 'GoogLeNet':
            if args.data_dir:
                model = GoogLeNet(in_channels=3)
            else:
                model = GoogLeNet()
        elif args.model == 'ResNet18':
            model = ResNet18(Residual)
        else:
            print(f'No model {args.model}')
            exit(0)

        # 加载模型权重 - 根据数据路径生成数据集名称
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        if args.data_dir:
            dataset_name = os.path.basename(os.path.normpath(args.data_dir))
        else:
            dataset_name = 'FashionMNIST'
        model_filename = f'{args.model}_{dataset_name}_best.pth'
        model_path = os.path.join(BASE_DIR, model_filename)
        if not os.path.exists(model_path):
            print(f'模型文件不存在：{model_path}')
            exit(0)
        model.load_state_dict(torch.load(model_path))
        print(f'加载模型：{model_path}')

        # 加载测试数据集
        if args.data_dir:
            data_path = args.data_dir
            print(f"使用本地测试数据集：{data_path}")
        else:
            data_path = None
            print("使用 FashionMNIST 测试集")

        test_loader = load_data(args.photo_size, args.batch_size, data_path, mode='test')
        test(model, test_loader)
