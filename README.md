# UTKFace + ResNet50 性别/年龄多任务分类实验

本项目使用 PyTorch 和 ImageNet 预训练 ResNet50，同时预测：

- 性别：二分类，0=female，1=male
- 年龄：按年龄段分类（默认 0–9、10–19、…、80–89、90+，共 10 类）

## 1. 创建 Anaconda 环境

```bash
conda create -n utkface python=3.10 -y
conda activate utkface
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install pandas pillow scikit-learn matplotlib tqdm
```

没有 NVIDIA GPU 时，把第一条 `pip install` 换成：

```bash
pip install torch torchvision torchaudio
```

## 2. 准备数据

从 UTKFace 数据集下载图片，解压后放到：

```text
utkface_resnet50/data/UTKFace/
```

文件名格式应为：`年龄_性别_种族_日期.jpg`，例如 `25_1_2_20170116174525125.jpg`。

## 3. 在 PyCharm 中运行

打开 `utkface_resnet50` 目录，设置 Python Interpreter 为 `utkface` 环境。

训练：

```bash
python train.py --data_dir data/UTKFace --epochs 20 --batch_size 32
```

训练结果在 `runs/`，最佳模型为 `runs/best.pt`，训练曲线为 `runs/curves.png`。

单张图片预测：

```bash
python predict.py --checkpoint runs/best.pt --image data/UTKFace/25_1_2_20170116174525125.jpg
```

## 4. 任务说明

这是一个多任务学习模型：共享 ResNet50 特征提取器，再接两个分类头。总损失为：

```text
total_loss = gender_loss + age_loss
```

默认年龄段是 10 类。如果要改成精确年龄回归，可把年龄头改成 1 个输出，并使用 MSELoss 或 SmoothL1Loss。
