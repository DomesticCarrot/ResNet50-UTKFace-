# 单张图片预测脚本：加载 best.pt，输出性别和年龄段。
import argparse
import torch
from PIL import Image
from torchvision import transforms
from train import MultiTaskResNet50, class_to_age_text


def main(args):
    # 1. 加载训练设备、模型结构和训练好的参数。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = MultiTaskResNet50(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    # 2. 使用与验证集相同的尺寸调整和 ImageNet 标准化方式。
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    image = tf(Image.open(args.image).convert("RGB")).unsqueeze(0).to(device)
    # 3. 推理时关闭梯度，减少显存占用。
    with torch.no_grad():
        gender_logits, age_logits = model(image)
    gender_prob = gender_logits.softmax(1)[0]
    age_prob = age_logits.softmax(1)[0]
    # 4. 取概率最大的类别作为最终预测结果。
    gender = int(gender_prob.argmax())
    age_cls = int(age_prob.argmax())
    print(f"gender: {'male' if gender == 1 else 'female'} (confidence={gender_prob[gender].item():.3f})")
    print(f"age group: {class_to_age_text(age_cls)} (confidence={age_prob[age_cls].item():.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    main(parser.parse_args())
