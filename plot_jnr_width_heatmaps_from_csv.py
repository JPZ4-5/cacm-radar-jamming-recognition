# plot_jnr_width_heatmaps_from_csv.py
#
# 作用：
#   只基于 evaluate_and_plot_jnr_width_heatmap.py 已经输出的
#   jnr_width_heatmap_results.csv 重新绘制所有单张热力图。
#
# 不做的事：
#   不加载模型；
#   不重新分类；
#   不生成 panel；
#   不生成 png。
#
# 默认输出：
#   corr=1.0 和 corr=0.0 两组；
#   每组生成 CACM、ERM、CACM-ERM 三张图；
#   每张图生成中文和英文两个 PDF。
#
# 输出文件示例：
#   jnr_width_heatmap_corr_1p0_cacm_cn.pdf
#   jnr_width_heatmap_corr_1p0_cacm_en.pdf
#   jnr_width_heatmap_corr_1p0_erm_cn.pdf
#   jnr_width_heatmap_corr_1p0_erm_en.pdf
#   jnr_width_heatmap_corr_1p0_delta_cn.pdf
#   jnr_width_heatmap_corr_1p0_delta_en.pdf
#   jnr_width_heatmap_corr_0p0_cacm_cn.pdf
#   ...

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_int_list(value):
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value):
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def corr_value_tag(value):
    return f"{float(value):.1f}".replace(".", "p")


def build_font(font_path):
    if font_path and os.path.exists(font_path):
        return fm.FontProperties(fname=font_path)
    return fm.FontProperties()


def make_matrix(df, method, test_corr, avg_jnr_values, pulse_widths):
    subset = df[(df["Method"] == method) & (np.isclose(df["TestCorr"], test_corr))]
    pivot = subset.pivot(index="PulseWidth", columns="AvgJNR", values="MacroAccuracy")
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


def pulse_width_tick_labels(matrix, tick_labels=None):
    if tick_labels and len(tick_labels) == len(matrix.index):
        return list(tick_labels)
    return [str(v) for v in matrix.index]


def annotation_color(value, cmap, norm):
    """
    根据热力图格子的背景颜色自动选择数字颜色。

    深色背景使用白色数字，浅色背景使用黑色数字，避免高识别率深色格子中
    黑色数字不清楚的问题。
    """
    rgba = cmap(norm(value))
    r, g, b = rgba[:3]
    # W3C relative luminance.
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.45 else "black"


def draw_heatmap_pdf(
    matrix,
    save_path,
    x_label,
    y_label,
    y_tick_labels,
    cbar_label,
    label_font,
    en_font,
    cmap,
    vmin=None,
    vmax=None,
    center_zero=False,
    pad_inches=0.01,
):
    # 字号参考 plot_roc_confmatrix.py 的 plot_confusion_matrix：
    # 轴标签 18，热力图内数字 18 且加粗。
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
    ax.set_yticklabels(pulse_width_tick_labels(matrix, y_tick_labels))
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

    # 尽量减少白边。pad_inches 设得很小，避免 Acrobat 中再裁切。
    fig.savefig(save_path, format="pdf", bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="jnr_width_heatmap_results.csv")
    parser.add_argument("--output_dir", type=str, default=".")
    parser.add_argument("--test_corr_values", type=parse_float_list, default=parse_float_list("1.0,0.0"))
    parser.add_argument("--avg_jnr_values", type=parse_int_list, default=parse_int_list("-10,-8,-6,-4,-2,0,2,4,6,8,10"))
    parser.add_argument("--pulse_widths", type=parse_int_list, default=parse_int_list("300,350,400,450,500"))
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
    df["MacroAccuracy"] = df["MacroAccuracy"] * 100.0

    language_configs = {
        "cn": {
            "font": cn_font,
            "x_label": "平均JNR（dB）",
            "y_label": "脉宽（采样点）",
            "cbar_acc": "宏平均识别率（%）",
            "cbar_delta": "识别率提升（百分点）",
        },
        "en": {
            "font": en_font,
            "x_label": "Avg-JNR (dB)",
            "y_label": "Pulse Width (μs)",
            "y_tick_labels": ("15", "17.5", "20", "22.5", "25"),
            "cbar_acc": "Macro Accuracy (%)",
            "cbar_delta": "Accuracy Gain (percentage points)",
        },
    }

    for test_corr in args.test_corr_values:
        corr_tag = corr_value_tag(test_corr)

        cacm_matrix = make_matrix(df, "CACM", test_corr, args.avg_jnr_values, args.pulse_widths)
        erm_matrix = make_matrix(df, "ERM", test_corr, args.avg_jnr_values, args.pulse_widths)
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

        for lang, lang_cfg in language_configs.items():
            for plot_name, plot_cfg in matrix_configs.items():
                save_path = os.path.join(
                    args.output_dir,
                    f"jnr_width_heatmap_corr_{corr_tag}_{plot_name}_{lang}.pdf",
                )

                draw_heatmap_pdf(
                    matrix=plot_cfg["matrix"],
                    save_path=save_path,
                    x_label=lang_cfg["x_label"],
                    y_label=lang_cfg["y_label"],
                    y_tick_labels=lang_cfg.get("y_tick_labels"),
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

