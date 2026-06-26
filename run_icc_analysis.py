# run_icc_analysis.py
import numpy as np
import pandas as pd
import networkx as nx
import os
from dowhy import gcm
import seaborn as sns
import matplotlib.pyplot as plt
from dowhy.utils import plot, bar_plot
from dowhy.gcm.falsify import plot_local_insights, apply_suggestions, falsify_graph, FalsifyConst
import warnings
warnings.filterwarnings('ignore')

save_path = './results/icc_causal_data.parquet'


def convert_to_percentage(value_dictionary):
    total_absolute_sum = np.sum([abs(v) for v in value_dictionary.values()])
    return {k: abs(v) / total_absolute_sum * 100 for k, v in value_dictionary.items()}

jamm_dict = {
    'NPJ': 'Smart',
    'CNJ': 'Smart',
    'BJ': 'Suppression',
    'SMSP': 'Deception',
    'DFTJ': 'Deception',
    'ISRJ': 'Deception',
    'CSJ': 'Deception',
    'RGPO': 'Deception',
    'VGPO': 'Deception',
    'AJ': 'Suppression',
    'SJ': 'Suppression',
    'SMSP_SJ': 'Combine',
    'CSJ_ISRJ': 'Combine',
    'CNJ_DFTJ': 'Combine',
}

if __name__ == "__main__":

    # 1. 确保数据存在
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"找不到数据文件: {save_path}。请先运行 PyTorch 特征提取脚本。")

    results_pd = pd.read_parquet(save_path)

    results_pd['Jamm_Type'] = results_pd['True_Label'].map(jamm_dict).astype('category')

    # 可选：绘制各变量的分布图看看是否正常
    # for col in results_pd.columns:
    #     plt.figure()
    #     sns.histplot(results_pd[col], kde=True)
    #     plt.title(f'{col} Distribution')
    #     plt.show()

    # 2. 定义三层因果图 (Diagnostic DAG)
    # Layer 1 (Params) -> Layer 2 (State) -> Layer 3 (Loss)
    causal_graph = nx.DiGraph([
        # Label 决定了不同类别的 baseline 难度
        ('Jamm_Type', 'JNR_causal_dB'),
        ('Jamm_Type', 'Bandwidth'),
        ('Jamm_Type', 'A_width'),

        # 物理参数 -> 导致特征畸变 (Drift)
        ('JNR_causal_dB', 'Loss'),
        ('Bandwidth', 'Loss'),
        ('A_width', 'Loss'),
    ])

    # 绘制因果图
    plot(causal_graph, figure_size=(10, 8))

    gcm.util.general.set_random_seed(42)

    # 3. 初始化 SCM
    scm = gcm.StructuralCausalModel(causal_graph)

    # 4. 自动分配因果机制
    # 注意：这里我们全是连续变量，DoWhy 的 auto 模块会非常聪明地使用
    # HistGradientBoostRegressor 来拟合非线性关系。
    print(">>> 正在自动分配因果机制...")
    summary_auto_assignment = (
        gcm.auto.assign_causal_mechanisms(
            scm,
            results_pd,
            quality=gcm.auto.AssignmentQuality.BEST  # 为了速度可以改成 GOOD，追求极限用 BEST
        )
    )
    print(summary_auto_assignment)

    # 5. 拟合模型
    print(">>> 正在拟合 SCM...")
    gcm.fit(scm, results_pd)

    # 6. 评估因果模型
    print(">>> 评估因果模型...")
    summary_evaluation = gcm.evaluate_causal_model(scm, results_pd, evaluate_causal_structure=False)
    print(summary_evaluation)

    # 7. Falsify 检验 (验证你定义的这三层图是否符合数据的统计独立性)
    print(">>> 运行 Falsify 检验...")
    from dowhy.gcm.model_evaluation import EvaluateCausalModelConfig

    config = EvaluateCausalModelConfig(n_jobs=60)
    falsify_result = falsify_graph(
        causal_graph,
        results_pd,
        n_permutations=100,
        independence_test=config.independence_test_falsify,
        conditional_independence_test=config.conditional_independence_test_falsify,
        significance_level=config.falsify_graph_significance_level,
        n_jobs=config.n_jobs,
        allow_data_subset=False,
        suggestions=True
    )
    print(falsify_result)

    # 绘制 Falsify 建议图 (如果图结构有错，它会建议加连线，比如 JNR 可能直接连到了 Loss)
    try:
        plot_local_insights(causal_graph, falsify_result, method=FalsifyConst.VALIDATE_CM)
        # plot(apply_suggestions(causal_graph, falsify_result))
    except Exception as e:
        print(f"Falsify Plotting Skipped: {e}")

    # 8. 核心操作：计算 ICC (Intrinsic Causal Influence)
    print(">>> 计算内在因果影响 (ICC)...")
    # 我们看谁对最终的 Loss 方差贡献最大
    iccs_loss = gcm.intrinsic_causal_influence(scm, target_node='Loss')
    print("ICC 绝对值:", iccs_loss)

    # 绘制百分比柱状图
    perc_iccs = convert_to_percentage(iccs_loss)
    print("ICC 百分比:", perc_iccs)

    bar_plot(perc_iccs, ylabel='Variance contribution in %', xticks_rotation=19)

    # 可选：如果你想知道参数是如何影响特征漂移的，也可以单独计算
    # iccs_drift = gcm.intrinsic_causal_influence(scm, target_node='Feature_Drift')
    # bar_plot(convert_to_percentage(iccs_drift), ylabel='Drift Variance contribution %')