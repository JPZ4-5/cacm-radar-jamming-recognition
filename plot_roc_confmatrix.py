import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import auc

# ==========================================
# 👇 在这里修改你的类别名称 👇
# ==========================================
CUSTOM_LABELS = [
    'NPJ',
    'CNJ',
    'BJ',
    'SMSP',
    'DFTJ',
    'ISRJ',
    'CSJ',
    'RGPO',
    'VGPO',
    'AJ',
    'SJ',
    'SMSP_SJ',
    'CSJ_ISRJ',
    'CNJ_DFTJ',
]


# ==========================================

def load_data(input_dir):
    """加载混淆矩阵和ROC数据"""
    cm_path = os.path.join(input_dir, "test_confusion_matrix.npy")
    roc_path = os.path.join(input_dir, "test_roc_data.pt")

    cm_data = None
    roc_data = None

    if os.path.exists(cm_path):
        try:
            cm_data = np.load(cm_path)
            print(f"[INFO] Loaded Confusion Matrix from {cm_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load CM: {e}")
    else:
        print(f"[WARNING] Confusion Matrix file not found at {cm_path}")

    if os.path.exists(roc_path):
        try:
            # weights_only=False 用于处理旧版本 PyTorch 保存的非纯权重文件
            roc_data = torch.load(roc_path, weights_only=False)
            print(f"[INFO] Loaded ROC Data from {roc_path}")
        except Exception as e:
            print(f"[ERROR] Failed to load ROC data: {e}")
    else:
        print(f"[WARNING] ROC file not found at {roc_path}")

    return cm_data, roc_data


def plot_confusion_matrix(cm, class_names, output_dir):
    """绘制并保存混淆矩阵热力图 (优化版：大字体，紧凑方块)"""
    # 检查类别数量是否匹配
    if len(class_names) != cm.shape[0]:
        print(f"[WARNING] 提供的类别名称数量 ({len(class_names)}) 与 混淆矩阵维度 ({cm.shape[0]}) 不一致！")
        if len(class_names) > cm.shape[0]:
            class_names = class_names[:cm.shape[0]]
        else:
            class_names = class_names + [str(i) for i in range(len(class_names), cm.shape[0])]

    # 1. 调整 figsize：稍微减小尺寸，可以让内容相对更紧凑，减少留白
    plt.figure(figsize=(10, 9))

    # 2. 绘制热力图
    # annot_kws={"size": 24}: 控制方块内数字的大小
    # cbar_kws={"shrink": 0.8}: 让右边的颜色条短一点
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                     xticklabels=class_names, yticklabels=class_names,
                     annot_kws={"size": 18, "weight": "bold"},
                     cbar_kws={"shrink": 0.8})

    # 3. 设置标题和轴标签字体 (字号加大)
    plt.title('Confusion Matrix', fontsize=22, pad=20)
    plt.ylabel('True Label', fontsize=18, labelpad=10)
    plt.xlabel('Predicted Label', fontsize=18, labelpad=10)

    # 4. 设置刻度标签字体 (字号加大)
    # rotation=45 让标签倾斜，防止重叠
    plt.xticks(fontsize=14, rotation=45, ha='right')
    plt.yticks(fontsize=14, rotation=0)

    plt.tight_layout()

    save_path = os.path.join(output_dir, "cm.pdf")
    plt.savefig(save_path)
    plt.close()
    print(f"[SUCCESS] Confusion Matrix plot saved to {save_path}")


def plot_roc_curves(roc_data, class_names, output_dir):
    """绘制并保存ROC曲线 (优化版：大图例)"""
    plt.figure(figsize=(12, 10))

    roc_values = list(roc_data.values())

    if len(roc_values) != len(class_names):
        print(f"[WARNING] ROC 数据曲线数量 ({len(roc_values)}) 与 自定义标签数量 ({len(class_names)}) 不一致。")

    for i, data in enumerate(roc_values):
        if i >= len(class_names):
            break

        label_name = class_names[i]
        fpr = data['fpr']
        tpr = data['tpr']
        roc_auc = auc(fpr, tpr)

        # lw=3: 加粗线条
        plt.plot(fpr, tpr, lw=3, label=f'{label_name} (AUC = {roc_auc:.2f})')

    # 对角线
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    # 加大轴标签字体
    plt.xlabel('False Positive Rate', fontsize=18)
    plt.ylabel('True Positive Rate', fontsize=18)
    plt.title('Receiver Operating Characteristic (ROC)', fontsize=22, pad=20)

    # 加大刻度字体
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    # 🌟 重点：加大图例字体，并放置在右下角
    plt.legend(loc="lower right", fontsize=16, frameon=True, shadow=True)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = os.path.join(output_dir, "roc.pdf")
    plt.savefig(save_path)
    plt.close()
    print(f"[SUCCESS] ROC Curve plot saved to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Draw plots with Custom Labels.")
    parser.add_argument("--input_dir", type=str,

                        # default="outputs/example_run",
                        # default="outputs/example_run",
                        default="outputs/example_run",
                        )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"[ERROR] Directory not found: {args.input_dir}")
        return

    print(f"[INFO] Using Custom Labels: {CUSTOM_LABELS}")

    cm, roc_data = load_data(args.input_dir)

    if cm is not None:
        plot_confusion_matrix(cm, CUSTOM_LABELS, args.input_dir)

    if roc_data is not None:
        plot_roc_curves(roc_data, CUSTOM_LABELS, args.input_dir)


if __name__ == "__main__":
    main()
