# 训练脚本：读取 UTKFace，训练 ResNet50 多任务模型，并保存最佳模型。
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, mean_absolute_error, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


# 年龄按 10 岁划分为一个类别，90 岁及以上统一归入最后一类。
AGE_BINS = list(range(0, 91, 10))
NUM_AGE_CLASSES = len(AGE_BINS)


def seed_everything(seed: int = 42):
    """固定随机种子，尽量保证多次实验结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def age_to_class(age: int) -> int:
    """把精确年龄转换为年龄段类别。"""
    return min(age // 10, NUM_AGE_CLASSES - 1)


def class_to_age_text(cls: int) -> str:
    return f"{AGE_BINS[cls]}+" if cls == NUM_AGE_CLASSES - 1 else f"{AGE_BINS[cls]}-{AGE_BINS[cls] + 9}"


def scan_utkface(data_dir: str) -> pd.DataFrame:
    """扫描文件名，并从 年龄_性别_种族_日期.jpg 中解析标签。"""
    rows = []
    for path in sorted(Path(data_dir).glob("*")):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        try:
            parts = path.stem.split("_")
            age, gender = int(parts[0]), int(parts[1])
            if 0 <= age <= 116 and gender in (0, 1):
                rows.append({"path": str(path), "age": age, "gender": gender, "age_cls": age_to_class(age)})
        except (ValueError, IndexError):
            continue
    if not rows:
        raise RuntimeError(f"在 {data_dir} 没有找到符合 年龄_性别_种族_日期.jpg 格式的图片")
    return pd.DataFrame(rows)


class UTKFaceDataset(Dataset):
    """PyTorch 数据集：读取图片、增强图片，并返回两个任务的标签。"""
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        # UTKFace 图片通常尺寸不一致，后续 transform 会统一缩放到 224x224。
        row = self.frame.iloc[idx]
        image = Image.open(row.path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(row.gender, dtype=torch.long), torch.tensor(row.age_cls, dtype=torch.long), torch.tensor(row.age, dtype=torch.float32)


class MultiTaskResNet50(nn.Module):
    """共享 ResNet50 特征提取器 + 性别分类头 + 年龄段分类头。"""
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.gender_head = nn.Linear(feature_dim, 2)
        self.age_head = nn.Linear(feature_dim, NUM_AGE_CLASSES)

    def forward(self, x):
        # 同一份视觉特征同时用于性别和年龄预测。
        feat = self.backbone(x)
        return self.gender_head(feat), self.age_head(feat)


def run_epoch(model, loader, criterion_gender, criterion_age, optimizer, device, train=True):
    """运行一轮训练或验证，并返回损失与主要指标。"""
    model.train(train)
    total_loss = 0.0
    gender_true, gender_pred, age_true, age_pred, exact_ages = [], [], [], [], []
    iterator = tqdm(loader, leave=False, desc="train" if train else "valid")
    for images, gender, age_cls, exact_age in iterator:
        images, gender, age_cls = images.to(device), gender.to(device), age_cls.to(device)
        with torch.set_grad_enabled(train):
            # 前向传播：得到性别 logits 和年龄段 logits。
            gender_logits, age_logits = model(images)
            # 多任务总损失 = 性别交叉熵 + 年龄段交叉熵。
            loss = criterion_gender(gender_logits, gender) + criterion_age(age_logits, age_cls)
            if train:
                # 训练模式下进行反向传播和参数更新；验证模式不更新参数。
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        total_loss += loss.item() * images.size(0)
        gender_true.extend(gender.cpu().numpy())
        gender_pred.extend(gender_logits.argmax(1).cpu().numpy())
        age_true.extend(age_cls.cpu().numpy())
        age_pred.extend(age_logits.argmax(1).cpu().numpy())
        exact_ages.extend(exact_age.numpy())
    gender_acc = accuracy_score(gender_true, gender_pred)
    age_acc = accuracy_score(age_true, age_pred)
    age_mae = mean_absolute_error(exact_ages, [min(int(c) * 10 + 5, 95) for c in age_pred])
    return total_loss / len(loader.dataset), gender_acc, age_acc, age_mae, gender_true, gender_pred


def main(args):
    # 1. 固定随机性并选择 GPU/CPU。
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device={device}")
    # 2. 扫描数据集并解析标签。
    frame = scan_utkface(args.data_dir)
    # 3. 分层划分训练集、验证集、测试集，保证性别比例大致一致。
    train_df, temp_df = train_test_split(frame, test_size=args.val_ratio + args.test_ratio, random_state=args.seed, stratify=frame.gender)
    val_fraction = args.val_ratio / (args.val_ratio + args.test_ratio)
    val_df, test_df = train_test_split(temp_df, test_size=1 - val_fraction, random_state=args.seed, stratify=temp_df.gender)
    print(f"samples: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    # 4. 训练集使用随机增强；验证集和测试集只做确定性预处理。
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(0.15, 0.15, 0.15), transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    train_loader = DataLoader(UTKFaceDataset(train_df, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(UTKFaceDataset(val_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(UTKFaceDataset(test_df, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)

    # 5. 创建 ResNet50 多任务模型、损失函数、优化器和学习率调度器。
    model = MultiTaskResNet50(pretrained=not args.no_pretrained).to(device)
    criterion_gender = nn.CrossEntropyLoss(label_smoothing=0.05)
    criterion_age = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    best_val = -1
    history = []
    start_epoch = 1
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"找不到断点文件: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        scheduler.load_state_dict(resume_checkpoint["scheduler"])
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best_val = float(resume_checkpoint.get("best_val", -1))
        history = resume_checkpoint.get("history", [])
        print(f"从第 {start_epoch} 轮继续训练: {resume_path}")
    # 6. 逐轮训练，并在每轮结束后验证。
    for epoch in range(start_epoch, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion_gender, criterion_age, optimizer, device, True)
        va = run_epoch(model, val_loader, criterion_gender, criterion_age, None, device, False)
        scheduler.step()
        score = (va[1] + va[2]) / 2
        history.append([epoch, tr[0], va[0], tr[1], va[1], tr[2], va[2], va[3]])
        print(f"epoch {epoch:02d} | train loss {tr[0]:.4f} | val loss {va[0]:.4f} | gender acc {va[1]:.4f} | age-bin acc {va[2]:.4f} | age MAE {va[3]:.2f}")
        # 只保存验证集综合分数最好的模型，供最终测试和预测使用。
        if score > best_val:
            best_val = score
            torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "best.pt")
        # 每轮保存最新断点，程序中断后可以从 last.pt 继续。
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": best_val,
            "history": history,
            "args": vars(args),
        }, out_dir / "last.pt")

    # 7. 加载最佳验证模型，在从未参与训练的测试集上做最终评估。
    checkpoint = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    te = run_epoch(model, test_loader, criterion_gender, criterion_age, None, device, False)
    print(f"TEST | gender acc={te[1]:.4f}, age-bin acc={te[2]:.4f}, age MAE={te[3]:.2f}")
    print("gender confusion matrix:")
    print(confusion_matrix(te[4], te[5]))
    # 8. 保存训练历史，并绘制损失/准确率曲线。
    hist = pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "train_gender_acc", "val_gender_acc", "train_age_acc", "val_age_acc", "val_age_mae"])
    hist.to_csv(out_dir / "history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist.epoch, hist.train_loss, label="train"); axes[0].plot(hist.epoch, hist.val_loss, label="val"); axes[0].set_title("loss"); axes[0].legend()
    axes[1].plot(hist.epoch, hist.val_gender_acc, label="gender"); axes[1].plot(hist.epoch, hist.val_age_acc, label="age-bin"); axes[1].set_title("validation accuracy"); axes[1].legend()
    fig.tight_layout(); fig.savefig(out_dir / "curves.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data/UTKFace")
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--resume", type=str, default="", help="从 last.pt 或其他断点继续训练")
    main(parser.parse_args())
