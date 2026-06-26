import numpy as np
import pandas as pd
import networkx as nx
import os

import matplotlib.pyplot as plt
from dowhy.utils import plot, bar_plot
import warnings

# warnings.filterwarnings('ignore')  # 忽略一些拟合过程的警告

save_path = './results_gpu_confmatrix/icc_causal_data.parquet'
# 确保结果文件夹存在
os.makedirs('./results_gpu', exist_ok=True)


def convert_to_percentage(value_dictionary):
    total_absolute_sum = np.sum([abs(v) for v in value_dictionary.values()])
    # 防止除零
    if total_absolute_sum == 0:
        return {k: 0 for k, v in value_dictionary.items()}
    return {k: abs(v) / total_absolute_sum * 100 for k, v in value_dictionary.items()}


jamming_name = [
    'PNJ', 'CNJ', 'BJ', 'SMSP', 'DFTJ', 'ISRJ', 'CSJ', 'RGPO', 'VGPO', 'AJ', 'SJ',
    'SMSP_SJ', 'CSJ_ISRJ', 'CNJ_DFTJ',
]
jamm_dict = {
    'PNJ': 'Smart',
    'CNJ': 'Smart',
    'BJ': 'Suppression',
    'SMSP': 'Deception',
    'DFTJ': 'Deception',
    'ISRJ': 'Deception',
    'CSJ': 'Deception',
    'RGPOJ': 'Deception',
    'VGPOJ': 'Deception',
    'AJ': 'Suppression',
    'SJ': 'Suppression',
    'SMSP_SJ': 'Combine',
    'CSJ_ISRJ': 'Combine',
    'CNJ_DFTJ': 'Combine',
}

def test(causal_graph, results_pd, cls_name):
    from dowhy import gcm
    from dowhy.gcm.model_evaluation import EvaluateCausalModelConfig
    from dowhy.gcm.falsify import plot_local_insights, falsify_graph, FalsifyConst, plot_evaluation_results

    print(f"\n{'=' * 60}")
    print(f"🚀 开始分析类别: {cls_name}")
    print(f"{'=' * 60}")

    # 提取单一类别的数据
    df_cls = results_pd[results_pd['True_Label'] == cls_name].copy()

    # 为了稳定拟合，只保留需要的列
    df_eval = df_cls[['JNR_causal_dB', 'Bandwidth', 'A_width', 'Feature_Drift', 'Model_Entropy', 'Loss']]

    # 如果这个类的样本太少，跳过
    if len(df_eval) < 50:
        print(f"⚠️ 样本太少 ({len(df_eval)} < 50)，跳过。")
        return

    gcm.util.general.set_random_seed(42)
    scm = gcm.StructuralCausalModel(causal_graph)

    # 1. 自动分配机制
    print(">>> 正在分配因果机制...")
    gcm.auto.assign_causal_mechanisms(scm, df_eval, quality=gcm.auto.AssignmentQuality.BEST)

    # 2. 拟合
    print(">>> 正在拟合因果模型...")
    gcm.fit(scm, df_eval)

    # 3. 评估因果模型 (Evaluate)
    print("\n>>> [评估阶段] Evaluate Causal Model...")
    config = EvaluateCausalModelConfig(n_jobs=5)
    summary_evaluation = gcm.evaluate_causal_model(
        scm, df_eval,
        evaluate_causal_structure=False,
        config=config
    )
    print(summary_evaluation)
    print("\n>>> [评估阶段] Arrow Strength...")
    arrow_strengths = gcm.arrow_strength(scm, target_node="Loss")
    plot(
        scm.graph,
        causal_strengths=convert_to_percentage(arrow_strengths),
        filename=f'./results_gpu/Arrow_Strength_{cls_name}.pdf'
    )

    # 4. 图结构证伪 (Falsify)
    print("\n>>> [检验阶段] Falsify Graph...")

    try:
        falsify_result = falsify_graph(
            causal_graph,
            df_eval,
            n_permutations=100,
            independence_test=config.independence_test_falsify,
            conditional_independence_test=config.conditional_independence_test_falsify,
            significance_level=config.falsify_graph_significance_level,
            n_jobs=config.n_jobs,
            allow_data_subset=False,
            suggestions=True
        )
        print(falsify_result)
        plot_evaluation_results(falsify_result, savepath=f'./results_gpu/Eva_Results_{cls_name}.pdf')

        # 只输出建议和绘制 insights，坚决不应用 (apply_suggestions)
        plot_local_insights(
            causal_graph,
            falsify_result,
            method=FalsifyConst.VALIDATE_CM,
            filename=f'./results_gpu/Falsify_Insights_{cls_name}.pdf'  # 保存诊断图
        )
    except Exception as e:
        print(f"⚠️ Falsify 过程出现异常 (可能是统计检验未收敛): {e}")

    # 5. 计算 ICC
    print("\n>>>[归因阶段] 计算 Intrinsic Causal Influence (ICC)...")
    iccs_loss = gcm.intrinsic_causal_influence(scm, target_node='Loss')
    perc_iccs = convert_to_percentage(iccs_loss)

    print(f"[{cls_name}] Loss 的 ICC 方差贡献百分比:")
    for k, v in perc_iccs.items():
        print(f"  - {k}: {v:.2f}%")

    # 6. 绘图
    bar_plot(
        perc_iccs,
        ylabel=f'Variance contribution to Loss (%) - {cls_name}',
        xticks_rotation=19,
        filename=f'./results_gpu/ICC_{cls_name}.pdf'
    )
    print(f"✅ {cls_name} 分析完成！图表已保存至 ./results_gpu/")


if __name__ == "__main__":
    # 检查数据是否存在
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"找不到数据文件 {save_path}，请确认路径。")

    results_pd = pd.read_parquet(save_path)
    results_pd['True_Label'] = results_pd['True_Label'].replace('NCJ_DFTJ', 'CNJ_DFTJ')
    results_pd['Jamm_Type'] = results_pd['True_Label'].map(jamm_dict).astype('category')

    # 找出样本量最多的几个关键类别进行单独分析
    jamm_num = 14
    top_classes = results_pd['True_Label'].value_counts().head(jamm_num).index.tolist()
    print(f"=== 将对以下 {len(top_classes)} 个类别分别进行因果归因分析: {top_classes} ===")
    causal_graph_list = [
            ('JNR_causal_dB', 'Loss'),
            # ('Bandwidth', 'Loss'),
            # ('A_width', 'Loss'),

            ('JNR_causal_dB', 'Feature_Drift'),
            ('Bandwidth', 'Feature_Drift'),
            ('A_width', 'Feature_Drift'),

            ('JNR_causal_dB', 'Model_Entropy'),
            # ('Bandwidth', 'Model_Entropy'),
            ('A_width', 'Model_Entropy'),

            ('Feature_Drift', 'Loss'),
            ('Model_Entropy', 'Loss'),
        ]
    print(causal_graph_list)

    for cls_name in top_classes:
        # 注意：此处移除了 Jamm_Type，因为它在单一类别的切片中是常数，无方差
        causal_graph = nx.DiGraph(causal_graph_list)

        test(causal_graph, results_pd, cls_name)

    os.system("/usr/bin/shutdown")