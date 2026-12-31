# 独立评估脚本：不重新训练，只加载 best.pt 并在固定测试集上计算指标。
import argparse
from pathlib import Path

import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from train import UTKFaceDataset, MultiTaskResNet50, scan_utkface, run_epoch


def main(args):
    # 1. 选择设备，并使用与训练脚本相同的随机种子和划分比例。
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    # 2. 重新生成与训练时一致的测试集划分。
    frame = scan_utkface(args.data_dir)
    _, temp_df = train_test_split(frame, test_size=args.val_ratio + args.test_ratio, random_state=args.seed, stratify=frame.gender)
    val_fraction = args.val_ratio / (args.val_ratio + args.test_ratio)
    _, test_df = train_test_split(temp_df, test_size=1 - val_fraction, random_state=args.seed, stratify=temp_df.gender)
    # 3. 测试阶段不使用随机增强，避免每次评估结果变化。
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(UTKFaceDataset(test_df, transform), batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    # 4. 创建同样的模型结构，并加载训练好的参数。
    model = MultiTaskResNet50(pretrained=False).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model"])
    criterion_gender = nn.CrossEntropyLoss()
    criterion_age = nn.CrossEntropyLoss()
    # 5. 使用 train=False，只前向推理，不进行梯度计算和参数更新。
    result = run_epoch(model, loader, criterion_gender, criterion_age, None, device, train=False)
    print(f"device: {device}")
    print(f"test samples: {len(test_df)}")
    print(f"test loss: {result[0]:.4f}")
    print(f"gender accuracy: {result[1] * 100:.2f}%")
    print(f"age-group accuracy: {result[2] * 100:.2f}%")
    print(f"estimated-age MAE: {result[3]:.2f} years")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/UTKFace")
    parser.add_argument("--checkpoint", default="runs/best.pt")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
