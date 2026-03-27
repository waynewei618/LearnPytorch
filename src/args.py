import argparse


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('-m', '--model', type=str, default='LeNet')
    parser.add_argument('-b', '--batch_size', type=int, required=True)
    parser.add_argument('-p', '--photo_size', type=int, required=True)
    parser.add_argument('-d', '--data_dir', type=str, default=None, help='本地数据集路径，默认为 None 使用 FashionMNIST')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test'], help='运行模式：train 或 test')
    return parser.parse_args()
