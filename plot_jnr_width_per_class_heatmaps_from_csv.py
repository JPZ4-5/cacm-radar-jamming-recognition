# plot_jnr_width_per_class_heatmaps_from_csv.py
#
# 作用：
#   基于 jnr_width_heatmap_results.csv 中的 Class0Accuracy 到 Class13Accuracy，
#   为每一种干扰类型分别绘制 avg-JNR × 脉宽热力图，作为论文补充实验图。
#
# 特点：
#   不加载模型；
#   不重新分类；
#   不生成 png；
#   不生成 panel；
#   只从已有 CSV 生成 PDF；
#   每个格子的数字会根据背景深浅自动切换黑/白颜色；
#   保存时使用 bbox_inches="tight" 和很小的 pad_inches，尽量减少白边。
#
# 默认输出：
#   输出到 per_class_heatmaps 文件夹；
#   对 14 种干扰分别绘制；
#   test_corr=1.0 和 0.0；
#   CACM、ERM、CACM-ERM 三类热力图；
#   中文和英文两套 PDF。
#
# 默认总数：
#   14 类 × 2 个 corr × 3 种图 × 2 种语言 = 168 个 PDF。

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASS_NAMES = [
    "NPJ",
    "CNJ",
    "BJ",
    "SMSP",
    "DFTJ",
    "ISRJ",
    "CSJ",
    "RGPO",
    "VGPO",
    "AJ",
    "SJ",
    "SMSP_SJ",
    "CSJ_ISRJ",
    "CNJ_DFTJ",
]


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def corr_value_tag(value):
    return f"{float(value):.1f}".replace(".", "p")


def build_font(font_path):
    if font_path and os.path.exists(font_path):
        return fm.FontProperties(fname=font_path)
    return fm.FontProperties()


def make_matrix(df, method, test_corr, class_idx, avg_jnr_values, pulse_widths):
    value_col = f"Class{class_idx}Accuracy"
    if value_col not in df.columns:
        raise KeyError(f"CSV 中缺少列: {value_col}")

    subset = df[(df["Method"] == method) & (np.isclose(df["TestCorr"], test_corr))]
    pivot = subset.pivot(index="PulseWidth", columns="AvgJNR", values=value_col)
    return pivot.reindex(index=pulse_widths, columns=avg_jnr_values)


def set_tick_font(ax, en_font, font_size_tick):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(en_font)
        label.set_fontsize(font_size_tick)


def set_cbar_font(cbar, label, label_font, en_font, font_size_cbar, font_size_tick):
    cbar.set_label(label, fontproperties=label_font, fontsize=font_size_cbar)
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_fontproperties(en_font)
        tick_label.set_fontsize(font_size_tick)


def annotation_color(value, cmap, norm):
    rgba = cmap(norm(value))
    r, g, b = rgba[:3]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.45 else "black"


def draw_heatmap_pdf(
    matrix,
    save_path,
    x_label,
    y_label,
    cbar_label,
    label_font,
    en_font,
    cmap,
    vmin=None,
    vmax=None,
    center_zero=False,
    pad_inches=0.01,
):
    font_size_label = 18
    font_size_tick = 16
    font_size_annot = 18
    font_size_cbar = 16

    fig, ax = plt.subplots(figsize=(11.2, 6.8), dpi=300)

    if center_zero:
        abs_max = max(1.0, np.nanmax(np.abs(matrix.values)))
        im = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=-abs_max, vmax=abs_max)
    else:
        im = ax.imshow(matrix.values, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    cmap_obj = im.cmap
    norm_obj = im.norm

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([str(v) for v in matrix.columns])
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([str(v) for v in matrix.index])
    set_tick_font(ax, en_font, font_size_tick)

    ax.set_xlabel(x_label, fontproperties=label_font, fontsize=font_size_label, labelpad=10)
    ax.set_ylabel(y_label, fontproperties=label_font, fontsize=font_size_label, labelpad=10)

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
                    fontsize=font_size_annot,
                    fontweight="bold",
                    color=annotation_color(value, cmap_obj, norm_obj),
                )

    cbar = fig.colorbar(im, ax=ax)
    set_cbar_font(cbar, cbar_label, label_font, en_font, font_size_cbar, font_size_tick)

    fig.savefig(save_path, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="jnr_width_heatmap_results.csv")
    parser.add_argument("--output_dir", type=str, default="per_class_heatmaps")
    parser.add_argument("--test_corr_values", type=parse_float_list, default=parse_float_list("1.0,0.0"))
    parser.add_argument("--avg_jnr_values", type=parse_int_list, default=parse_int_list("-10,-8,-6,-4,-2,0,2,4,6,8,10"))
    parser.add_argument("--pulse_widths", type=parse_int_list, default=parse_int_list("300,350,400,450,500"))
    parser.add_argument("--plot_types", type=parse_str_list, default=parse_str_list("cacm,erm,delta"))
    parser.add_argument("--languages", type=parse_str_list, default=parse_str_list("cn,en"))
    parser.add_argument("--cn_font_path", type=str, default="")
    parser.add_argument("--en_font_path", type=str, default="")
    parser.add_argument("--pad_inches", type=float, default=0.01)
    args = parser.parse_args()

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    os.makedirs(args.output_dir, exist_ok=True)

    cn_font = build_font(args.cn_font_path)
    en_font = build_font(args.en_font_path)

    df = pd.read_csv(args.csv_path)

    class_cols = [f"Class{i}Accuracy" for i in range(len(CLASS_NAMES))]
    missing_cols = [col for col in class_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"CSV 缺少以下按类别准确率列: {missing_cols}")

    # ClassXAccuracy 在原 CSV 中是 0-1，这里统一转成百分比。
    df[class_cols] = df[class_cols] * 100.0

    language_configs = {
        "cn": {
            "font": cn_font,
            "x_label": "平均JNR（dB）",
            "y_label": "脉宽（采样点）",
            "cbar_acc": "识别率（%）",
            "cbar_delta": "识别率提升（百分点）",
        },
        "en": {
            "font": en_font,
            "x_label": "Avg-JNR (dB)",
            "y_label": "Pulse Width (samples)",
            "cbar_acc": "Accuracy (%)",
            "cbar_delta": "Accuracy Gain (percentage points)",
        },
    }

    valid_plot_types = {"cacm", "erm", "delta"}
    invalid_plot_types = set(args.plot_types) - valid_plot_types
    if invalid_plot_types:
        raise ValueError(f"Unsupported plot_types: {sorted(invalid_plot_types)}")

    valid_languages = {"cn", "en"}
    invalid_languages = set(args.languages) - valid_languages
    if invalid_languages:
        raise ValueError(f"Unsupported languages: {sorted(invalid_languages)}")

    for class_idx, class_name in enumerate(CLASS_NAMES):
        for test_corr in args.test_corr_values:
            corr_tag = corr_value_tag(test_corr)

            cacm_matrix = make_matrix(df, "CACM", test_corr, class_idx, args.avg_jnr_values, args.pulse_widths)
            erm_matrix = make_matrix(df, "ERM", test_corr, class_idx, args.avg_jnr_values, args.pulse_widths)
            delta_matrix = cacm_matrix - erm_matrix

            matrix_configs = {
                "cacm": {
                    "matrix": cacm_matrix,
                    "cmap": "YlGnBu",
                    "vmin": 0,
                    "vmax": 100,
                    "center_zero": False,
                    "cbar_key": "cbar_acc",
                },
                "erm": {
                    "matrix": erm_matrix,
                    "cmap": "YlGnBu",
                    "vmin": 0,
                    "vmax": 100,
                    "center_zero": False,
                    "cbar_key": "cbar_acc",
                },
                "delta": {
                    "matrix": delta_matrix,
                    "cmap": "RdBu_r",
                    "vmin": None,
                    "vmax": None,
                    "center_zero": True,
                    "cbar_key": "cbar_delta",
                },
            }

            for lang in args.languages:
                lang_cfg = language_configs[lang]

                for plot_type in args.plot_types:
                    plot_cfg = matrix_configs[plot_type]
                    save_name = f"{class_name}_corr_{corr_tag}_{plot_type}_{lang}.pdf"
                    save_path = os.path.join(args.output_dir, save_name)

                    draw_heatmap_pdf(
                        matrix=plot_cfg["matrix"],
                        save_path=save_path,
                        x_label=lang_cfg["x_label"],
                        y_label=lang_cfg["y_label"],
                        cbar_label=lang_cfg[plot_cfg["cbar_key"]],
                        label_font=lang_cfg["font"],
                        en_font=en_font,
                        cmap=plot_cfg["cmap"],
                        vmin=plot_cfg["vmin"],
                        vmax=plot_cfg["vmax"],
                        center_zero=plot_cfg["center_zero"],
                        pad_inches=args.pad_inches,
                    )
                    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()

