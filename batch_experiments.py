# batch_experiments.py
import os
import subprocess
import argparse
import itertools
from multiprocessing import Pool, Manager
from functools import partial
import pandas as pd
import numpy as np
from collections import defaultdict
import sys

# 从您的配置文件管理器导入
from config_manager import get_cacm_configs, get_erm_configs, make_config_hashable
import shutil  # ### 新增：导入 shutil 模块用于删除文件夹

def check_if_job_completed(config, run_id, script_name):
    """
    检查一个实验任务是否已经成功完成。如果未完成，则删除其输出目录。

    完成的标志修改为：
    1. 对应的输出目录存在。
    2. checkpoints 文件夹不存在（已被清理）。
    3. metrics.csv 存在且包含有效的 'test_acc' 数据（意味着 trainer.test() 已执行）。
    """
    run_dir = ""

    # --- 步骤 1: 根据脚本类型构建预期的 run_dir 路径 ---
    if script_name == 'batch_cacm_multiclass.py':
        attr_types_str = "-".join(config['attr_types'])
        config_str = (
            f"type={attr_types_str}_lambda_cau={config['lambda_cau']}_lambda_ind={config['lambda_ind']}_"
            f"eeq={config['e_eq_a_param']}_econd={config['use_econd']}_"
            f"gamma={config['gamma']}_lr={config['lr']}_dp={float(config['dropout'])}_"
            f"wd={config['weight_decay']}_bb={config['backbone_type']}"
        )
        run_dir = os.path.join(config['output_dir'], f"{config_str}_run{run_id}")
    elif script_name == 'batch_erm.py':
        run_dir = os.path.join(
            config['output_dir'],
            f"ERM_lr={config['lr']}_dp={float(config['dropout'])}_"
            f"wd={config['weight_decay']}_bb={config['backbone_type']}_run{run_id}"
        )
    else:
        return False

    # ### 新增：定义一个内部清理函数，避免代码重复 ###
    def cleanup_and_return_false():
        # 仅当 run_dir 路径存在时才尝试删除
        if os.path.exists(run_dir):
            print(f"检测到不完整或损坏的作业。正在清理目录: {run_dir}")
            try:
                shutil.rmtree(run_dir)
                print(f"目录 {run_dir} 已成功删除。")
            except OSError as e:
                print(f"错误：删除目录 {run_dir} 失败: {e.strerror}")
        return False

    # --- 步骤 2: 检查 checkpoints 文件夹 ---
    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    if config.get('enable_checkpointing', False) and os.path.exists(checkpoints_dir):
        # 如果开启了 checkpointing 且文件夹依然存在，说明清理步骤未执行
        return cleanup_and_return_false()

    # --- 步骤 3: 检查 metrics.csv 文件和内容 ---
    metrics_path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(metrics_path):
        # 注意：这里我们不调用 cleanup，因为如果连 metrics.csv 都没有，
        # 可能意味着程序一开始就失败了，或者 run_dir 本身就不存在。
        # cleanup 函数内部的 os.path.exists(run_dir) 会处理这个问题。
        return cleanup_and_return_false()

    try:
        if os.path.getsize(metrics_path) == 0:
            return cleanup_and_return_false()

        df = pd.read_csv(metrics_path)

        # 1. 检查是否存在 test_acc 列
        if 'test_acc' not in df.columns:
            return cleanup_and_return_false()

        # 2. 检查 test_acc 列是否有非空值
        # 只要有一行有值，就说明 trainer.test() 跑完了并记录了结果
        if df['test_acc'].dropna().empty:
            return cleanup_and_return_false()

        # [已删除] 检查 epoch 数量的逻辑
        # 由于 Early Stopping，我们不再强制要求 epoch 数量达到最大值

    except Exception:
        # 任何文件读取或处理错误都意味着任务不完整
        return cleanup_and_return_false()

    # 所有检查都通过，任务成功完成
    return True


# <--- 修改点 1: 新增动态调度 Worker 函数 --->
def run_experiment_worker_dynamic(job_info, gpu_queue):
    """
    动态调度 Worker：
    不再预先知道自己用哪个GPU，而是去队列里领一个空闲的 GPU ID。
    """
    # 解包任务信息 (注意：这里没有 gpu_id 了)
    config, run_id, script_name = job_info

    # 1. 从队列获取 GPU ID (如果队列空了，进程会在这里阻塞等待，直到有 GPU 被归还)
    # print(f"Run {run_id} is waiting for a GPU...") # 可选调试信息
    gpu_id = gpu_queue.get()

    try:
        # 2. 调用原本的执行逻辑 (复用你现有的函数)
        run_experiment_worker(job_info, gpu_id)
    finally:
        # 3. 任务结束（无论成功失败），把 GPU ID 放回队列，供下一个任务使用
        gpu_queue.put(gpu_id)


def run_experiment_worker(job_info, gpu_id):
    """
    工作函数，负责构建命令并在指定GPU上运行单个实验。
    """
    config, run_id, script_name = job_info

    # 1. 设置CUDA_VISIBLE_DEVICES环境变量
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"--> [GPU:{gpu_id}] Starting {script_name} Run ID: {run_id} with config: {config}")

    # 2. 构建命令行参数
    cmd = [sys.executable, script_name, '--run_id', str(run_id)]
    for key, value in config.items():
        if isinstance(value, (list, tuple)):
            if not value and key == 'e_eq_a_param':
                processed_value = ""
            else:
                processed_value = ','.join(map(str, value))
        else:
            processed_value = str(value)
        cmd.extend([f'--{key}', processed_value])

    # 3. 执行命令
    try:
        subprocess.run(
            cmd, env=env, check=True, capture_output=True, text=True
        )
        print(f"--- [GPU:{gpu_id}] Finished {script_name} Run ID: {run_id}.")
    except subprocess.CalledProcessError as e:
        print(f"!!! [GPU:{gpu_id}] ERROR in {script_name} Run ID: {run_id} !!!")
        print(f"--- STDOUT ---\n{e.stdout}")
        print(f"--- STDERR ---\n{e.stderr}")
    return True


def summarize_results(all_jobs, output_dir):
    """
    在所有实验运行结束后，解析CSV日志，计算、打印并保存结果摘要。
    统计各类指标的平均值与标准差。
    """
    print("\n" + "=" * 100)
    print("           Experiment Results Summary")
    print("=" * 100 + "\n")

    # 在字典中增加各指标的列表
    results_by_config = defaultdict(lambda: {
        'scores': [], 'steps': [],
        'precision': [], 'recall': [], 'f1': [], 'map': [],
        'auroc': [], 'hamming': [], 'jaccard': [],
        'config_obj': None
    })

    # --- 1. 收集所有运行的指标数据 ---
    for job_info in all_jobs:
        config, run_id, script_name = job_info
        run_dir = ""

        if script_name == 'batch_cacm_multiclass.py':
            attr_types_str = "-".join(config['attr_types'])
            config_str = (
                f"type={attr_types_str}_lambda_cau={config['lambda_cau']}_lambda_ind={config['lambda_ind']}_"
                f"eeq={config['e_eq_a_param']}_econd={config['use_econd']}_gamma={config['gamma']}_lr={config['lr']}_"
                f"dp={float(config['dropout'])}_wd={config['weight_decay']}_bb={config['backbone_type']}"
            )
            run_dir = os.path.join(config['output_dir'], f"{config_str}_run{run_id}")

        elif script_name == 'batch_erm.py':
            run_dir = os.path.join(
                config['output_dir'],
                f"ERM_lr={config['lr']}_dp={float(config['dropout'])}_"
                f"wd={config['weight_decay']}_bb={config['backbone_type']}_run{run_id}"
            )
        else:
            print(f"Warning: Unknown script name '{script_name}'. Skipping summary.")
            continue

        metrics_path = os.path.join(run_dir, "metrics.csv")

        try:
            if os.path.exists(metrics_path):
                df = pd.read_csv(metrics_path)

                # 确保必需的列存在
                if 'test_acc' in df.columns and 'step' in df.columns:

                    # 辅助函数：安全地获取特定列的最后一步非空值
                    def get_final_val(col_name):
                        if col_name in df.columns:
                            s = df[col_name].dropna()
                            if not s.empty:
                                return s.iloc[-1]
                        return 0.0

                    final_acc = get_final_val('test_acc')
                    if final_acc == 0.0:  # 假设没能正常获取到acc则跳过
                        continue

                    final_step = df['step'].max()

                    # 提取全部附加指标
                    final_prec = get_final_val('test_Precision_macro')
                    final_rec = get_final_val('test_Recall_macro')
                    final_f1 = get_final_val('test_F1_macro')
                    final_map = get_final_val('test_mAP')
                    final_auroc = get_final_val('test_AUROC_macro')
                    final_hamming = get_final_val('test_HammingDistance')
                    final_jaccard = get_final_val('test_JaccardIndex_macro')

                    config_key = make_config_hashable(config)
                    results_by_config[config_key]['scores'].append(final_acc)
                    results_by_config[config_key]['steps'].append(final_step)
                    results_by_config[config_key]['precision'].append(final_prec)
                    results_by_config[config_key]['recall'].append(final_rec)
                    results_by_config[config_key]['f1'].append(final_f1)
                    results_by_config[config_key]['map'].append(final_map)
                    results_by_config[config_key]['auroc'].append(final_auroc)
                    results_by_config[config_key]['hamming'].append(final_hamming)
                    results_by_config[config_key]['jaccard'].append(final_jaccard)

                    results_by_config[config_key]['config_obj'] = config
            else:
                print(f"Warning: Log file not found. Searched at: {metrics_path}")

        except Exception as e:
            print(f"Error processing file {metrics_path}: {e}")

    # --- 2. 计算统计数据，格式化输出，并准备保存 ---
    if not results_by_config:
        print("No results found to summarize.")
        return

    # 控制台打印只保留核心指标（以免太长导致换行难看），但CSV保存全部内容
    print(
        f"{'Mean Acc(%)':<12} | {'Mean F1(%)':<12} | {'Mean mAP(%)':<12} | {'Avg Steps':<10} | {'Runs':<5} | {'Configuration'}")
    print("-" * 100)

    summary_data_for_csv = []
    sorted_results = sorted(
        results_by_config.values(),
        key=lambda x: np.mean(x['scores']) if x['scores'] else -1,
        reverse=True
    )

    for result in sorted_results:
        # 辅助计算均值和方差，支持百分比转换
        def calc_mean_std(metric_list, is_pct=True):
            if not metric_list:
                return 0.0, 0.0
            mult = 100.0 if is_pct else 1.0
            return np.mean(metric_list) * mult, np.std(metric_list) * mult

        mean_acc, std_acc = calc_mean_std(result['scores'])
        mean_prec, std_prec = calc_mean_std(result['precision'])
        mean_rec, std_rec = calc_mean_std(result['recall'])
        mean_f1, std_f1 = calc_mean_std(result['f1'])
        mean_map, std_map = calc_mean_std(result['map'])
        mean_auroc, std_auroc = calc_mean_std(result['auroc'])
        mean_jac, std_jac = calc_mean_std(result['jaccard'])
        # 汉明距离不是百分比，不需要乘以100
        mean_ham, std_ham = calc_mean_std(result['hamming'], is_pct=False)

        steps = result['steps']
        mean_steps = int(np.mean(steps)) if steps else 0
        num_runs = len(result['scores'])
        config = result['config_obj']

        display_config = {k: v for k, v in config.items() if
                          k not in ['output_dir', 'data_dir', 'domain_names',
                                    'train_envs', 'val_envs', 'test_envs',
                                    'epochs', 'batch_size', 'enable_checkpointing']}

        print(
            f"{mean_acc:<12.2f} | {mean_f1:<12.2f} | {mean_map:<12.2f} | {mean_steps:<10d} | {num_runs:<5} | {display_config}")

        # 构建需要保存的 CSV 行字典
        csv_row = {
            'mean_acc_percent': mean_acc, 'std_dev_acc': std_acc,
            'mean_Precision_percent': mean_prec, 'std_dev_Precision': std_prec,
            'mean_Recall_percent': mean_rec, 'std_dev_Recall': std_rec,
            'mean_F1_percent': mean_f1, 'std_dev_F1': std_f1,
            'mean_mAP_percent': mean_map, 'std_dev_mAP': std_map,
            'mean_AUROC_percent': mean_auroc, 'std_dev_AUROC': std_auroc,
            'mean_Jaccard_percent': mean_jac, 'std_dev_Jaccard': std_jac,
            'mean_Hamming': mean_ham, 'std_dev_Hamming': std_ham,
            'mean_steps': mean_steps,
            'num_runs': num_runs,
        }

        # 将参数配置信息追加到字典中
        for key, val in config.items():
            csv_row[key] = str(val)

        summary_data_for_csv.append(csv_row)

    # --- 3. 将摘要保存到CSV文件 ---
    if summary_data_for_csv:
        summary_df = pd.DataFrame(summary_data_for_csv)

        # 将我们提前定义的统计指标排在前面，参数信息排在后面
        stat_cols = [
            'mean_acc_percent', 'std_dev_acc', 'mean_Precision_percent', 'std_dev_Precision',
            'mean_Recall_percent', 'std_dev_Recall', 'mean_F1_percent', 'std_dev_F1',
            'mean_mAP_percent', 'std_dev_mAP', 'mean_AUROC_percent', 'std_dev_AUROC',
            'mean_Jaccard_percent', 'std_dev_Jaccard', 'mean_Hamming', 'std_dev_Hamming',
            'mean_steps', 'num_runs'
        ]
        param_cols = [col for col in summary_df.columns if col not in stat_cols]
        cols_order = stat_cols + param_cols

        summary_df = summary_df[cols_order]
        csv_save_path = os.path.join(output_dir, "experiment_summary.csv")
        try:
            summary_df.to_csv(csv_save_path, index=False)
            print(f"\n✅ Summary successfully saved to: {csv_save_path}")
        except Exception as e:
            print(f"\n❌ Failed to save summary CSV file: {e}")

    print("\n" + "=" * 100 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="批量运行雷达干扰识别实验")
    parser.add_argument("--num_workers", type=int, default=5, help="并行运行的进程数")
    parser.add_argument("--runs_per_config", type=int, default=5, help="每组超参数重复运行的次数")
    parser.add_argument("--output_dir", type=str, default="final_tests/models", help="所有实验的根输出目录")
    parser.add_argument("--gpu_ids", type=str, default="-1", help="可用的GPU ID列表，以逗号分隔")
    parser.add_argument("--skip_erm", action='store_true', help="是否跳过ERM基线")
    parser.add_argument("--skip_cacm", action='store_true', help="是否跳过CACM实验")
    parser.add_argument("--data_dir", type=str, default="jamm_dataset/Main_SNR_-15_TestCorr_0.1", help="数据集路径")
    parser.add_argument("--batch_size", type=int, default=512, help="批大小")
    parser.add_argument("--epochs", type=int, default=40, help="训练迭代次数")
    parser.add_argument("--disable_checkpointing", action='store_true', help="是否不存储ckpt，影响测试表现")
    parser.add_argument("--load_n", type=int, default=2000)
    parser.add_argument("--load_percentage", type=float, default=0.2)
    #parser.add_argument("--backbone_type", type=str, default="swinv2_tiny_window8_256")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    all_jobs_to_run = []
    skipped_job_count = 0

    # --- 准备所有可能的任务组合 ---
    potential_jobs = []

    # --- 准备CACM任务 ---
    if not args.skip_cacm:
        cacm_configs = get_cacm_configs()
        print(f"Generated {len(cacm_configs)} unique CACM configurations.")
        cacm_output_dir = os.path.join(args.output_dir, 'cacm')
        for config in cacm_configs:
            config['output_dir'] = cacm_output_dir
            config['data_dir'] = args.data_dir
            config['batch_size'] = args.batch_size
            config['epochs'] = args.epochs
            config['enable_checkpointing'] = not args.disable_checkpointing
            config['load_n'] = args.load_n
            config['load_percentage'] = args.load_percentage
            for i in range(args.runs_per_config):
                potential_jobs.append((config, i, 'batch_cacm_multiclass.py'))

    # --- 准备ERM任务 ---
    if not args.skip_erm:
        erm_configs = get_erm_configs()
        print(f"Generated {len(erm_configs)} unique ERM configurations.")
        erm_output_dir = os.path.join(args.output_dir, 'erm')
        for config in erm_configs:
            config['output_dir'] = erm_output_dir
            config['data_dir'] = args.data_dir
            config['batch_size'] = args.batch_size
            config['epochs'] = args.epochs
            config['enable_checkpointing'] = not args.disable_checkpointing
            config['load_n'] = args.load_n
            config['load_percentage'] = args.load_percentage
            for i in range(args.runs_per_config):
                potential_jobs.append((config, i, 'batch_erm.py'))

    if not potential_jobs:
        print("No tasks to run. Please check your configuration and options.")
        exit()

    print(f"\nChecking {len(potential_jobs)} potential jobs for completion status...")

    # --- 过滤掉已经完成的任务 ---
    for job_info in potential_jobs:
        if check_if_job_completed(*job_info):
            skipped_job_count += 1
        else:
            all_jobs_to_run.append(job_info)

    if skipped_job_count > 0:
        print(f"Found and skipped {skipped_job_count} already completed jobs.")

    if not all_jobs_to_run:
        print("\nAll specified experiment runs have already been completed. Nothing to do.")
        summarize_results(potential_jobs, args.output_dir)
        exit()

    # <--- 修改点 2: 修改主程序调度逻辑 --->

    # --- GPU 资源池准备 ---
    if args.gpu_ids == '-1':
        gpu_ids_list = [i for i in range(args.num_workers)]
    else:
        gpu_ids_list = [int(gid.strip()) for gid in args.gpu_ids.split(',')]

    # 计算每个 GPU 允许同时运行几个任务
    # 例如：6个GPU，6个worker -> 每个GPU跑1个
    # 例如：2个GPU，6个worker -> 每个GPU跑3个
    workers_per_gpu = max(1, args.num_workers // len(gpu_ids_list))

    # 计算实际的最大并行度 (Total Slots)
    total_slots = len(gpu_ids_list) * workers_per_gpu

    print(f"\nAvailable GPUs: {len(gpu_ids_list)}")
    print(f"Concurrency strategy: {workers_per_gpu} run(s) per GPU.")
    print(f"Total parallel execution slots: {total_slots}")
    print(f"Total jobs to run: {len(all_jobs_to_run)}")

    # 使用 Manager 管理共享队列
    with Manager() as manager:
        # 1. 创建共享队列
        gpu_queue = manager.Queue()

        # 2. 填充队列 (把 GPU ID 放入池子中)
        # 如果 gpu_ids=[0, 1] 且 workers_per_gpu=2，队列将包含 [0, 0, 1, 1]
        for gid in gpu_ids_list:
            for _ in range(workers_per_gpu):
                gpu_queue.put(gid)

        # 3. 绑定函数参数 (把 queue 传进去)
        bound_worker = partial(run_experiment_worker_dynamic, gpu_queue=gpu_queue)

        # 4. 启动进程池
        # 进程池大小设置为 total_slots 即可，这样能保证所有 GPU 槽位都被利用
        # 如果 args.num_workers 比 total_slots 大，多余的进程也只是在等 queue，不如直接限制住
        pool_size = total_slots

        print(f"Starting process pool with size: {pool_size}...")

        with Pool(processes=pool_size) as pool:
            # 注意：这里用 map 而不是 starmap
            # 因为 all_jobs_to_run 里的元素是 (config, run_id, script_name)
            # 正好对应 bound_worker 的第一个参数 job_info
            pool.map(bound_worker, all_jobs_to_run, chunksize=1)

    print("\nAll experiments finished.")

    # --- 运行结束后进行结果汇总 ---
    summarize_results(potential_jobs, args.output_dir)