# evaluate_and_plot_jnr_width_heatmap.py
#
# 作用：
#   对预生成的 test_corr × avg-JNR × 脉宽网格测试集逐一评估，
#   分别加载已经训练好的 CACM 与 ERM 模型，计算每个网格点上的分类性能，
#   最终输出三类热力图：
#       1. CACM 宏平均识别率热力图
#       2. ERM 宏平均识别率热力图
#       3. CACM - ERM 性能提升热力图
#
# 与 evaluate_and_plot_snr.py 的关系：
#   模型构造方式、checkpoint 加载逻辑、默认模型路径都保持一致；
#   区别在于本脚本不再沿 SNR/JNR 单轴评估，而是沿二维参数空间评估：
#       分组：TestCorr，即测试集 JNR-类别组相关性
#       横轴：AvgJNR，即 MATLAB 生成脚本中的 avg_jnr_dB
#       纵轴：PulseWidth，即 LFM 脉宽采样点数
#
# 指标选择：
#   本脚本同时保存 OverallAccuracy 和 MacroAccuracy。
#   热力图默认使用 MacroAccuracy，因为测试集虽设计为 14 类均衡，但宏平均更能体现
#   “各干扰类别在参数空间上的普适识别性能”，避免 overall accuracy 掩盖部分类别退化。
import argparse
import os

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models.jamming_network import RadarClassifierNew, RadarTimmModel


# =========================
# 字体设置
# =========================
# 仿照 plot_icc_bar.py：中文和英文分别使用显式 FontProperties。
cn_font = fm.FontProperties(family="SimSun")
en_font = fm.FontProperties(family="Times New Roman")

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

# 字号参考 plot_roc_confmatrix.py 中 plot_confusion_matrix：
# 标题 22，轴标签 18，刻度 14；热力图数字参考 annot_kws size=18 且加粗。
FONT_SIZE_TITLE = 22
FONT_SIZE_LABEL = 18
FONT_SIZE_TICK = 16
FONT_SIZE_ANNOT = 18
FONT_SIZE_CBAR = 16

LANGUAGE_TEXT = {
    "cn": {
        "suffix": "cn",
        "font": cn_font,
        "x_label": "平均JNR（dB）",
        "y_label": "脉宽（采样点）",
        "cbar_acc": "宏平均识别率（%）",
        "cbar_delta": "识别率提升（百分点）",
        "cacm_title": "CACM宏平均识别率",
        "erm_title": "ERM宏平均识别率",
        "delta_title": "CACM-ERM识别率提升",
        "panel_titles": ("CACM", "ERM", "CACM-ERM"),
    },
    "en": {
        "suffix": "en",
        "font": en_font,
        "x_label": "Avg-JNR (dB)",
        "y_label": "Pulse Width (μs)",
        "y_tick_labels": ("15", "17.5", "20", "22.5", "25"),
        "cbar_acc": "Macro Accuracy (%)",
        "cbar_delta": "Accuracy Gain (percentage points)",
        "cacm_title": "CACM Macro Accuracy",
        "erm_title": "ERM Macro Accuracy",
        "delta_title": "CACM - ERM",
        "panel_titles": ("CACM", "ERM", "CACM - ERM"),
    },
}


def build_and_load_model(ckpt_path, device):
    """
    构造模型并加载 checkpoint。

    这里刻意保持和 evaluate_and_plot_snr.py 相同的调用方式：
    - backbone: convnextv2_pico.fcmae_ft_in1k
    - input_shape: (1, 224, 224)
    - classifier: RadarClassifierNew, 14 类输出
    - checkpoint state_dict 中去掉 "model." 前缀后加载到 torch.nn.Sequential

    这样可以保证本热力图实验只改变测试数据参数空间，不改变模型结构或加载方式。
    """
    print(f"\nInitializing model and loading checkpoint: {os.path.basename(ckpt_path)}")
    featurizer = RadarTimmModel(
        model_name="convnextv2_pico.fcmae_ft_in1k",
        input_shape=(1, 224, 224),
        pretrained=False,
        drop_path_rate=0.2,
    )
    classifier = RadarClassifierNew(
        in_features=featurizer.n_outputs,
        num_classes=14,
        dropout=0.2,
    )
    model = torch.nn.Sequential(featurizer, classifier)

    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint["state_dict"]

    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k[6:]] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    return model


def signed_value_tag(value):
    """
    将 avg-JNR 数值转为与 MATLAB 生成脚本一致的目录标签。

    例如：
        -10 -> m10
          0 -> z0
         10 -> p10
    """
    value = int(value)
    if value < 0:
        return f"m{abs(value)}"
    if value > 0:
        return f"p{value}"
    return "z0"


def corr_value_tag(value):
    """
    将 test_corr 数值转为与 MATLAB 生成脚本一致的目录标签。

    例如：
        1.0 -> 1p0
        0.0 -> 0p0
        0.1 -> 0p1
    """
    return f"{float(value):.1f}".replace(".", "p")


def dataset_folder_name(avg_jnr, pulse_width, test_corr):
    """
    根据 test_corr、avg-JNR 和脉宽拼出数据集目录名。

    注意：这里目录名中的 JNR 指的是 avg-JNR 的网格坐标，
    不是每条样本的单一固定 JNR。
    """
    return f"Corr_{corr_value_tag(test_corr)}_JNR_{signed_value_tag(avg_jnr)}_PW_{int(pulse_width)}"


def read_wvd_shape(data_dir):
    """
    从 wvd_axes.parquet 读取 STFT 图像原始形状。

    这里复制 MulLabelsDataset 中的关键逻辑，但不再依赖其 test 分支固定读取
    1400 条样本的设定。这样 MATLAB 端生成 700、1400 或其他数量的测试样本时，
    本脚本都可以直接按 parquet 实际行数评估。
    """
    axis_file = os.path.join(data_dir, "wvd_axes.parquet")
    if not os.path.exists(axis_file):
        raise FileNotFoundError(f"wvd_axes.parquet not found: {axis_file}")

    axis_table = pd.read_parquet(axis_file)
    wvd_shape = axis_table.iloc[0]["wvd_shape"]
    wvd_shape = np.asarray(wvd_shape, dtype=int).ravel()
    if wvd_shape.size < 2:
        raise ValueError(f"Invalid wvd_shape in {axis_file}: {wvd_shape}")
    return int(wvd_shape[0]), int(wvd_shape[1])


def load_test_dataset_from_parquet(data_dir, target_shape=(224, 224), norm_type="log"):
    """
    直接从 test.parquet 加载测试集，并构造 TensorDataset。

    为什么不用 MulLabelsDataset：
        原 MulLabelsDataset 在 set_name='test' 时固定读取 1400 条样本。
        当前你把 MATLAB 生成脚本中的 test_size 设为了 700；如果继续使用原 loader，
        会因为 parquet 只有 700 行而报错。

    本函数保留原 loader 的核心数据处理：
        1. 读取 wvd_amplitude；
        2. 按 wvd_shape 和 MATLAB column-major 顺序 reshape；
        3. 使用 log 归一化；
        4. resize 到 224×224；
        5. 读取 jamming_flags 作为 one-hot 标签。
    """
    parquet_file = os.path.join(data_dir, "test.parquet")
    if not os.path.exists(parquet_file):
        raise FileNotFoundError(f"test.parquet not found: {parquet_file}")

    df = pd.read_parquet(parquet_file)
    if df.empty:
        raise ValueError(f"Empty test parquet: {parquet_file}")

    h, w = read_wvd_shape(data_dir)
    data = df["wvd_amplitude"].values
    expected_length = h * w
    if not all(len(arr) == expected_length for arr in data):
        raise ValueError(f"All wvd_amplitude arrays must have length {expected_length}")

    stacked_2d = np.stack(data)
    reshaped_3d = stacked_2d.reshape(-1, h, w, order="F")
    tensor_result = torch.from_numpy(reshaped_3d.astype(np.float32)).to(torch.float32)

    if norm_type == "linear":
        max_vals = tensor_result.amax(dim=(1, 2), keepdim=True)
        max_vals = torch.where(max_vals == 0, torch.ones_like(max_vals), max_vals)
        normalized_tensor = tensor_result / max_vals
    elif norm_type == "log":
        log_range = 60.0
        tensor_log = 10 * torch.log10(tensor_result)
        max_vals_log = tensor_log.amax(dim=(1, 2), keepdim=True)
        min_threshold = max_vals_log - log_range
        tensor_log_clipped = torch.max(tensor_log, min_threshold)
        normalized_tensor = (tensor_log_clipped - min_threshold) / log_range
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")

    images = normalized_tensor.unsqueeze(1)
    if target_shape is not None and images.shape[-2:] != target_shape:
        images = T.Resize(target_shape)(images)

    labels_np = np.stack(df["jamming_flags"].values)
    labels = torch.tensor(labels_np, dtype=torch.float32)

    return TensorDataset(images, labels)


def evaluate_model(model, test_data_dir, device):
    """
    在一个网格点测试集上评估单个模型。

    输入：
        model:
            已加载好 checkpoint 的 CACM 或 ERM 模型。
        test_data_dir:
            一个目录，例如 jamm_dataset_jnr_width_grid/JNR_z0_PW_500。
            目录下应包含 test.parquet 和 wvd_axes.parquet。
        device:
            cuda 或 cpu。

    输出：
        overall_accuracy:
            所有样本混合后的总体识别率。
        macro_accuracy:
            先计算每个类别的识别率，再对 14 类取平均。
            热力图使用该指标。
        per_class_accuracy:
            每个类别各自的识别率，写入 CSV，方便之后做更细粒度分析。
        total:
            实际评估样本数。
    """
    if not os.path.exists(test_data_dir):
        print(f"Warning: dataset not found, skipping: {test_data_dir}")
        return None

    # 直接读取 parquet 实际行数，兼容 test_size=700 或 1400。
    test_dataset = load_test_dataset_from_parquet(
        test_data_dir,
        target_shape=(224, 224),
        norm_type="log",
    )
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

    num_classes = 14

    # correct/total 用于 overall accuracy。
    correct = 0
    total = 0

    # class_correct/class_total 用于 per-class accuracy 和 macro accuracy。
    # 这里放在 CPU tensor 上累积，避免为了统计频繁创建 Python list。
    class_correct = torch.zeros(num_classes, dtype=torch.long)
    class_total = torch.zeros(num_classes, dtype=torch.long)

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating", leave=False):
            x, y = batch[0].to(device), batch[1].to(device)

            # parquet 中的 jamming_flags 是 one-hot 标签，转为类别索引用于多类分类。
            y_true = torch.argmax(y, dim=1)

            # 模型是 torch.nn.Sequential(featurizer, classifier)。
            # 与 evaluate_and_plot_snr.py 一样，显式分两步前向，避免改变原有调用方式。
            features = model[0](x)
            logits = model[1](features)
            preds = torch.argmax(logits, dim=1)

            # 总体正确数。
            correct_mask = preds == y_true
            correct += correct_mask.sum().item()
            total += y_true.size(0)

            # 按类别累计正确数和样本数。
            # 如果之后某个测试集类别不均衡，macro_accuracy 仍然按“类别平均”计算。
            y_true_cpu = y_true.cpu()
            correct_cpu = correct_mask.cpu()
            for class_idx in range(num_classes):
                class_mask = y_true_cpu == class_idx
                class_total[class_idx] += class_mask.sum()
                class_correct[class_idx] += correct_cpu[class_mask].sum()

    per_class_acc = torch.full((num_classes,), torch.nan, dtype=torch.float32)
    valid_classes = class_total > 0
    per_class_acc[valid_classes] = (
        class_correct[valid_classes].float() / class_total[valid_classes].float()
    )

    # overall_accuracy 是样本级平均。
    overall_accuracy = correct / total

    # macro_accuracy 是类别级平均。测试集理论上 14 类均衡，但论文中报告宏平均更稳妥。
    macro_accuracy = torch.nanmean(per_class_acc).item()

    return {
        "overall_accuracy": overall_accuracy,
        "macro_accuracy": macro_accuracy,
        "per_class_accuracy": per_class_acc.numpy(),
        "total": total,
    }


def build_default_paths(models_base_path):
    """
    默认 checkpoint 路径。

    这里保持 evaluate_and_plot_snr.py 中使用的 CACM run3 和 ERM run2，
    以保证新增热力图实验和已有论文结果使用同一组模型。

    如果需要换模型，只改 models_base_path 下的相对路径即可；
    模型加载函数和评估逻辑不需要变化。
    """
    ckpt_causal = os.path.join(
        models_base_path,
        "cacm/type=causal-ind_lambda_cau=1e-05_lambda_ind=0.01_eeq=[1]_econd=False_gamma=0.0005_lr=0.0001_dp=0.2_wd=0.01_bb=convnextv2_pico.fcmae_ft_in1k_run3/checkpoints/epoch=16-step=255-val_acc=0.7575.ckpt",
    )
    ckpt_erm = os.path.join(
        models_base_path,
        "erm/ERM_lr=5e-05_dp=0.2_wd=0.01_bb=convnextv2_pico.fcmae_ft_in1k_run2/checkpoints/epoch=36-step=555-val_acc=0.7100.ckpt",
    )
    return ckpt_causal, ckpt_erm


def parse_int_list(value):
    """
    将命令行中的逗号分隔字符串转成整数列表。

    例如：
        "--avg_jnr_values -10,-5,0,5,10"
        "--pulse_widths 300,400,500"
    """
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    """
    将命令行中的逗号分隔字符串转成浮点数列表。

    例如：
        "--test_corr_values 1.0,0.0"
        "--test_corr_values 1.0,0.1,0.0"
    """
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def make_heatmap_matrix(df, method, test_corr, value_col, avg_jnr_values, pulse_widths):
    """
    将长表结果转换为热力图矩阵。

    输入 df 中每一行是：
        Method, TestCorr, AvgJNR, PulseWidth, MacroAccuracy, ...

    输出矩阵：
        行：PulseWidth
        列：AvgJNR
        值：value_col，例如 MacroAccuracy

    test_corr 用于筛选当前要画的相关性条件。

    reindex 的作用是强制热力图按照命令行参数给定的顺序排列，
    即使某些网格点缺失，也会以 NaN 留空，便于发现漏评估的数据集。
    """
    subset = df[(df["Method"] == method) & (np.isclose(df["TestCorr"], test_corr))]
    pivot = subset.pivot(index="PulseWidth", columns="AvgJNR", values=value_col)
    pivot = pivot.reindex(index=pulse_widths, columns=avg_jnr_values)
    return pivot


def set_tick_font(ax):
    """统一设置坐标轴刻度字体。"""
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(en_font)
        label.set_fontsize(FONT_SIZE_TICK)


def set_cbar_font(cbar, label, font_prop):
    """统一设置颜色条字体。"""
    cbar.set_label(label, fontproperties=font_prop, fontsize=FONT_SIZE_CBAR)
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontproperties(en_font)
        tick_label.set_fontsize(FONT_SIZE_TICK)


def pulse_width_tick_labels(matrix, lang_cfg):
    """Return display labels for pulse-width ticks."""
    configured_labels = lang_cfg.get("y_tick_labels")
    if configured_labels and len(configured_labels) == len(matrix.index):
        return list(configured_labels)
    return [str(v) for v in matrix.index]


def annotation_color(value, cmap, norm):
    """
    根据格子背景亮度自动选择标注数字颜色。
    深色背景用白色，浅色背景用黑色。
    """
    rgba = cmap(norm(value))
    r, g, b = rgba[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.45 else "black"


def plot_single_heatmap(
    matrix,
    title,
    output_base,
    cmap,
    language="en",
    vmin=None,
    vmax=None,
    center=None,
    fmt=".1f",
    is_delta=False,
):
    """
    绘制单张热力图。

    用途：
        - CACM Macro Accuracy
        - ERM Macro Accuracy
        - Delta: CACM - ERM

    对于准确率热力图，颜色范围固定为 0 到 100；
    对于差值热力图，以 0 为中心，正值表示 CACM 优于 ERM，负值表示 CACM 低于 ERM。
    """
    lang_cfg = LANGUAGE_TEXT[language]
    label_font = lang_cfg["font"]

    fig, ax = plt.subplots(figsize=(11.2, 6.8), dpi=300)
    im = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    if center is not None:
        abs_max = np.nanmax(np.abs(matrix.values))
        im.set_clim(-abs_max, abs_max)
    cmap_obj = im.cmap
    norm_obj = im.norm

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([str(v) for v in matrix.columns])
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(pulse_width_tick_labels(matrix, lang_cfg))
    set_tick_font(ax)
    ax.set_xlabel(lang_cfg["x_label"], fontproperties=label_font, fontsize=FONT_SIZE_LABEL, labelpad=10)
    ax.set_ylabel(lang_cfg["y_label"], fontproperties=label_font, fontsize=FONT_SIZE_LABEL, labelpad=10)
    ax.set_title(title, fontproperties=label_font, fontsize=FONT_SIZE_TITLE, pad=18)

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix.values[row, col]
            if np.isfinite(value):
                ax.text(
                    col,
                    row,
                    format(value, fmt),
                    ha="center",
                    va="center",
                    fontproperties=en_font,
                    fontsize=FONT_SIZE_ANNOT,
                    fontweight="bold",
                    color=annotation_color(value, cmap_obj, norm_obj),
                )

    cbar = fig.colorbar(im, ax=ax)
    set_cbar_font(cbar, lang_cfg["cbar_delta"] if is_delta else lang_cfg["cbar_acc"], label_font)
    fig.tight_layout()
    fig.savefig(f"{output_base}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def plot_panel(cacm_matrix, erm_matrix, delta_matrix, output_base, language="en"):
    """
    绘制三联图。

    三联图适合放入论文：
        左：CACM 宏平均识别率
        中：ERM 宏平均识别率
        右：CACM - ERM 提升幅度

    这样可以同时回答两个问题：
        1. 单个方法在不同 avg-JNR 和脉宽下是否稳定；
        2. CACM 相比 ERM 的优势是否在参数空间中具有普适性。
    """
    lang_cfg = LANGUAGE_TEXT[language]
    label_font = lang_cfg["font"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), dpi=300, constrained_layout=True)
    matrices = [
        (lang_cfg["panel_titles"][0], cacm_matrix, "YlGnBu", 0, 100, False),
        (lang_cfg["panel_titles"][1], erm_matrix, "YlGnBu", 0, 100, False),
        (lang_cfg["panel_titles"][2], delta_matrix, "RdBu_r", None, None, True),
    ]

    for ax, (title, matrix, cmap, vmin, vmax, is_delta) in zip(axes, matrices):
        if is_delta:
            abs_max = max(1.0, np.nanmax(np.abs(matrix.values)))
            im = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=-abs_max, vmax=abs_max)
        else:
            im = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        cmap_obj = im.cmap
        norm_obj = im.norm

        ax.set_title(title, fontproperties=label_font, fontsize=FONT_SIZE_TITLE, pad=14)
        ax.set_xticks(np.arange(len(matrix.columns)))
        ax.set_xticklabels([str(v) for v in matrix.columns], rotation=45)
        ax.set_yticks(np.arange(len(matrix.index)))
        ax.set_yticklabels(pulse_width_tick_labels(matrix, lang_cfg))
        set_tick_font(ax)
        ax.set_xlabel(lang_cfg["x_label"], fontproperties=label_font, fontsize=FONT_SIZE_LABEL, labelpad=8)
        if ax is axes[0]:
            ax.set_ylabel(lang_cfg["y_label"], fontproperties=label_font, fontsize=FONT_SIZE_LABEL, labelpad=8)

        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix.values[row, col]
                if np.isfinite(value):
                    ax.text(
                        col,
                        row,
                        f"{value:.1f}",
                        ha="center",
                        va="center",
                        fontproperties=en_font,
                        fontsize=12,
                        fontweight="bold",
                        color=annotation_color(value, cmap_obj, norm_obj),
                    )

        cbar = fig.colorbar(im, ax=ax, shrink=0.82)
        set_cbar_font(cbar, "pp" if is_delta else "%", en_font)

    fig.savefig(f"{output_base}.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def save_summary(df, output_dir):
    """
    保存跨整个参数网格的汇总指标。

    输出 jnr_width_heatmap_summary.csv，包含：
        MeanMacroAccuracy:
            所有 avg-JNR × 脉宽网格点上的平均宏平均识别率。
        WorstMacroAccuracy:
            参数空间中最差网格点的宏平均识别率，用于体现极端条件下的稳健性。
        StdMacroAccuracy:
            参数空间上识别率的标准差，用于体现性能随参数变化的波动程度。
        MeanGainVsERM:
            CACM 相比 ERM 在全参数空间上的平均提升。

    这些表格指标可以配合热力图回应“应给出具有普适性的识别性能”。
    """
    rows = []
    for test_corr in sorted(df["TestCorr"].dropna().unique(), reverse=True):
        for method in ["CACM", "ERM"]:
            vals = df.loc[
                (df["Method"] == method) & (np.isclose(df["TestCorr"], test_corr)),
                "MacroAccuracy",
            ].dropna()
            if vals.empty:
                continue
            rows.append(
                {
                    "TestCorr": test_corr,
                    "Method": method,
                    "MeanMacroAccuracy": vals.mean(),
                    "WorstMacroAccuracy": vals.min(),
                    "StdMacroAccuracy": vals.std(ddof=0),
                }
            )

    summary = pd.DataFrame(rows)
    if not summary.empty:
        gains = []
        for _, row in summary.iterrows():
            if row["Method"] == "ERM":
                gains.append(0.0)
                continue
            same_corr = summary[np.isclose(summary["TestCorr"], row["TestCorr"])]
            erm_vals = same_corr.loc[same_corr["Method"] == "ERM", "MeanMacroAccuracy"]
            gains.append(row["MeanMacroAccuracy"] - erm_vals.iloc[0] if not erm_vals.empty else np.nan)
        summary["MeanGainVsERM"] = gains

    save_path = os.path.join(output_dir, "jnr_width_heatmap_summary.csv")
    summary.to_csv(save_path, index=False)
    print(f"Saved summary to: {save_path}")


def main():
    parser = argparse.ArgumentParser()

    # 默认路径使用相对路径；也可以通过命令行覆盖。
    # 在 Windows 本地运行时，可以通过命令行覆盖：
    #   --models_base_path final_tests/models
    #   --dataset_base_path jamm_dataset_jnr_width_grid
    parser.add_argument("--models_base_path", type=str, default="outputs/models")
    parser.add_argument("--dataset_base_path", type=str, default="jamm_dataset_jnr_width_grid")
    parser.add_argument("--output_dir", type=str, default=".")

    # avg-JNR 横轴。
    # 为兼容我前一版脚本，也保留 --jnr_values 作为别名，但内部统一命名为 avg_jnr_values。
    parser.add_argument(
        "--avg_jnr_values",
        "--jnr_values",
        dest="avg_jnr_values",
        type=parse_int_list,
        default=parse_int_list("-10,-8,-6,-4,-2,0,2,4,6,8,10"),
    )

    # 测试相关性设置。
    # 默认输出 corr=1.0 和 corr=0.0 两组热力图。
    parser.add_argument(
        "--test_corr_values",
        type=parse_float_list,
        default=parse_float_list("1.0,0.0"),
    )

    # 脉宽纵轴，单位是采样点，应与 MATLAB 生成脚本中的 pulse_widths 保持一致。
    parser.add_argument("--pulse_widths", type=parse_int_list, default=parse_int_list("300,350,400,450,500"))
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 构造默认 checkpoint 路径，并加载两个待比较模型。
    ckpt_causal, ckpt_erm = build_default_paths(args.models_base_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model_causal = build_and_load_model(ckpt_causal, device)
    model_erm = build_and_load_model(ckpt_erm, device)

    results = []
    models = [("CACM", model_causal), ("ERM", model_erm)]

    # 逐个网格点评估。
    # 循环顺序为 test_corr -> pulse_width -> avg-JNR。
    # 最终热力图会先按 TestCorr 分组，再通过 pivot 按 PulseWidth × AvgJNR 重排。
    for test_corr in args.test_corr_values:
        for pulse_width in args.pulse_widths:
            for avg_jnr in args.avg_jnr_values:
                data_dir = os.path.join(args.dataset_base_path, dataset_folder_name(avg_jnr, pulse_width, test_corr))
                print(
                    f"\nEvaluating corr={test_corr:.1f}, "
                    f"avg-JNR={avg_jnr:+d} dB, pulse width={pulse_width}: {data_dir}"
                )

                for method, model in models:
                    metrics = evaluate_model(model, data_dir, device)
                    if metrics is None:
                        continue

                    # 每个方法、每个 test_corr、每个网格点写一行结果。
                    # MacroAccuracy/OverallAccuracy 在 CSV 中保存为 0 到 1 的比例；
                    # 后续绘图前再乘以 100，便于图上显示百分比。
                    row = {
                        "Method": method,
                        "TestCorr": test_corr,
                        "AvgJNR": avg_jnr,
                        "PulseWidth": pulse_width,
                        "OverallAccuracy": metrics["overall_accuracy"],
                        "MacroAccuracy": metrics["macro_accuracy"],
                        "Total": metrics["total"],
                    }
                    for class_idx, acc in enumerate(metrics["per_class_accuracy"]):
                        row[f"Class{class_idx}Accuracy"] = acc
                    results.append(row)

                    print(
                        f"{method}: macro={metrics['macro_accuracy']:.4f}, "
                        f"overall={metrics['overall_accuracy']:.4f}"
                    )

    # 保存长表结果，后续即使不重新评估模型，也可以直接用该 CSV 重新画图或做统计。
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.output_dir, "jnr_width_heatmap_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved results to: {csv_path}")

    if df.empty:
        print("No results were produced.")
        return

    # 绘图时转成百分比。
    df_plot = df.copy()
    df_plot["MacroAccuracy"] = df_plot["MacroAccuracy"] * 100.0

    for test_corr in args.test_corr_values:
        corr_tag = corr_value_tag(test_corr)

        # 分别构造当前 test_corr 下的 CACM、ERM、差值矩阵。
        cacm_matrix = make_heatmap_matrix(
            df_plot, "CACM", test_corr, "MacroAccuracy", args.avg_jnr_values, args.pulse_widths
        )
        erm_matrix = make_heatmap_matrix(
            df_plot, "ERM", test_corr, "MacroAccuracy", args.avg_jnr_values, args.pulse_widths
        )
        delta_matrix = cacm_matrix - erm_matrix

        # 输出中文和英文两套 PDF，不再输出 PNG。
        for language in ("cn", "en"):
            lang_cfg = LANGUAGE_TEXT[language]
            suffix = lang_cfg["suffix"]

            plot_single_heatmap(
                cacm_matrix,
                f"{lang_cfg['cacm_title']} (corr={test_corr:.1f})",
                os.path.join(args.output_dir, f"jnr_width_heatmap_corr_{corr_tag}_cacm_{suffix}"),
                cmap="YlGnBu",
                language=language,
                vmin=0,
                vmax=100,
                is_delta=False,
            )
            plot_single_heatmap(
                erm_matrix,
                f"{lang_cfg['erm_title']} (corr={test_corr:.1f})",
                os.path.join(args.output_dir, f"jnr_width_heatmap_corr_{corr_tag}_erm_{suffix}"),
                cmap="YlGnBu",
                language=language,
                vmin=0,
                vmax=100,
                is_delta=False,
            )
            plot_single_heatmap(
                delta_matrix,
                f"{lang_cfg['delta_title']} (corr={test_corr:.1f})",
                os.path.join(args.output_dir, f"jnr_width_heatmap_corr_{corr_tag}_delta_{suffix}"),
                cmap="RdBu_r",
                language=language,
                center=0,
                fmt=".1f",
                is_delta=True,
            )

            plot_panel(
                cacm_matrix,
                erm_matrix,
                delta_matrix,
                os.path.join(args.output_dir, f"jnr_width_heatmap_corr_{corr_tag}_panel_{suffix}"),
                language=language,
            )

    # 输出跨参数空间的汇总表，用于补充“平均性能、最差性能、波动性”。
    save_summary(df_plot, args.output_dir)
    print("Saved heatmaps to output directory.")


if __name__ == "__main__":
    main()


