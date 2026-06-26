# batch_ablation_experiments.py
import argparse
import os
import shutil
import subprocess
import sys
from collections import defaultdict
from functools import partial
from multiprocessing import Manager, Pool

import numpy as np
import pandas as pd

from config_manager import make_config_hashable


def get_cacm_ablation_configs(include_full=False):
    common = {
        "lambda_cau": 1e-5,
        "lambda_ind": 1e-2,
        "use_eeq": True,
        "use_econd": False,
        "gamma": 5e-4,
        "lr": 1e-4,
        "dropout": 0.2,
        "weight_decay": 1e-2,
        "backbone_type": "convnextv2_pico.fcmae_ft_in1k",
        "domain_names": ("train1", "train2", "val", "test"),
        "train_envs": [0, 1],
        "val_envs": [2],
        "test_envs": [3],
    }

    configs = []
    if include_full:
        configs.append({
            **common,
            "method_name": "cacm_full",
            "attr_types": ["causal", "ind"],
            "attributes_to_load": ["JNR_causal_dB", "A_width"],
            "e_eq_a_param": [1],
        })

    configs.extend([
        {
            **common,
            "method_name": "cacm_wo_jnr",
            "attr_types": ["ind"],
            "attributes_to_load": ["A_width"],
            "e_eq_a_param": [0],
            "lambda_cau": 0.0,
        },
        {
            **common,
            "method_name": "cacm_wo_width",
            "attr_types": ["causal"],
            "attributes_to_load": ["JNR_causal_dB"],
            "e_eq_a_param": [],
            "lambda_ind": 0.0,
        },
    ])
    return configs


def get_invariant_configs(include_irm=True, include_vrex=True, lambda_irm=1.0, lambda_vrex=1.0):
    common = {
        "domain_names": ("train1", "train2", "val", "test"),
        "train_envs": [0, 1],
        "val_envs": [2],
        "test_envs": [3],
        "dropout": 0.2,
        "weight_decay": 1e-2,
        "lr": 5e-5,
        "backbone_type": "convnextv2_pico.fcmae_ft_in1k",
    }

    configs = []
    if include_irm:
        configs.append({
            **common,
            "method_name": "irm",
            "algorithm_name": "irm",
            "lambda_irm": lambda_irm,
            "lambda_vrex": 0.0,
        })
    if include_vrex:
        configs.append({
            **common,
            "method_name": "vrex",
            "algorithm_name": "vrex",
            "lambda_irm": 0.0,
            "lambda_vrex": lambda_vrex,
        })
    return configs


def _cacm_run_dir(config, run_id):
    attr_types_str = "-".join(config["attr_types"])
    config_str = (
        f"type={attr_types_str}_lambda_cau={config['lambda_cau']}_lambda_ind={config['lambda_ind']}_"
        f"eeq={config['e_eq_a_param']}_econd={config['use_econd']}_gamma={config['gamma']}_"
        f"lr={config['lr']}_dp={float(config['dropout'])}_wd={config['weight_decay']}_bb={config['backbone_type']}"
    )
    return os.path.join(config["output_dir"], f"{config_str}_run{run_id}")


def _invariant_run_dir(config, run_id):
    penalty_value = config["lambda_irm"] if config["algorithm_name"] == "irm" else config["lambda_vrex"]
    return os.path.join(
        config["output_dir"],
        f"{config['algorithm_name'].upper()}_lambda={penalty_value}_lr={config['lr']}_"
        f"dp={float(config['dropout'])}_wd={config['weight_decay']}_bb={config['backbone_type']}_run{run_id}"
    )


def get_run_dir(config, run_id, script_name):
    if script_name == "batch_cacm_multiclass.py":
        return _cacm_run_dir(config, run_id)
    if script_name == "batch_invariant.py":
        return _invariant_run_dir(config, run_id)
    raise ValueError(f"Unknown script name: {script_name}")


def check_if_job_completed(config, run_id, script_name):
    run_dir = get_run_dir(config, run_id, script_name)

    def cleanup_and_return_false():
        if os.path.exists(run_dir):
            print(f"检测到不完整或损坏的作业。正在清理目录: {run_dir}")
            shutil.rmtree(run_dir, ignore_errors=True)
        return False

    checkpoints_dir = os.path.join(run_dir, "checkpoints")
    if config.get("enable_checkpointing", False) and os.path.exists(checkpoints_dir):
        return cleanup_and_return_false()

    metrics_path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(metrics_path) or os.path.getsize(metrics_path) == 0:
        return cleanup_and_return_false()

    try:
        df = pd.read_csv(metrics_path)
        if "test_acc" not in df.columns or df["test_acc"].dropna().empty:
            return cleanup_and_return_false()
    except Exception:
        return cleanup_and_return_false()

    return True


def run_experiment_worker(job_info, gpu_id):
    config, run_id, script_name = job_info
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"--> [GPU:{gpu_id}] Starting {config.get('method_name', script_name)} Run ID: {run_id}")

    cmd = [sys.executable, script_name, "--run_id", str(run_id)]
    for key, value in config.items():
        if key == "method_name":
            continue
        if isinstance(value, (list, tuple)):
            processed_value = ",".join(map(str, value))
        else:
            processed_value = str(value)
        cmd.extend([f"--{key}", processed_value])

    try:
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
        print(f"--- [GPU:{gpu_id}] Finished {config.get('method_name', script_name)} Run ID: {run_id}.")
    except subprocess.CalledProcessError as e:
        print(f"!!! [GPU:{gpu_id}] ERROR in {config.get('method_name', script_name)} Run ID: {run_id} !!!")
        print(f"--- STDOUT ---\n{e.stdout}")
        print(f"--- STDERR ---\n{e.stderr}")
    return True


def run_experiment_worker_dynamic(job_info, gpu_queue):
    gpu_id = gpu_queue.get()
    try:
        run_experiment_worker(job_info, gpu_id)
    finally:
        gpu_queue.put(gpu_id)


def summarize_results(all_jobs, output_dir):
    results_by_config = defaultdict(lambda: {
        "scores": [], "precision": [], "recall": [], "f1": [], "map": [],
        "auroc": [], "steps": [], "config_obj": None, "script_name": None
    })

    def get_final_val(df, col_name):
        if col_name in df.columns:
            s = df[col_name].dropna()
            if not s.empty:
                return s.iloc[-1]
        return 0.0

    for config, run_id, script_name in all_jobs:
        run_dir = get_run_dir(config, run_id, script_name)
        metrics_path = os.path.join(run_dir, "metrics.csv")
        if not os.path.exists(metrics_path):
            print(f"Warning: Log file not found: {metrics_path}")
            continue

        try:
            df = pd.read_csv(metrics_path)
            final_acc = get_final_val(df, "test_acc")
            if final_acc == 0.0:
                continue

            config_key = make_config_hashable({
                k: v for k, v in config.items()
                if k not in ["output_dir", "data_dir", "enable_checkpointing"]
            })
            results_by_config[config_key]["scores"].append(final_acc)
            results_by_config[config_key]["precision"].append(get_final_val(df, "test_Precision_macro"))
            results_by_config[config_key]["recall"].append(get_final_val(df, "test_Recall_macro"))
            results_by_config[config_key]["f1"].append(get_final_val(df, "test_F1_macro"))
            results_by_config[config_key]["map"].append(get_final_val(df, "test_mAP"))
            results_by_config[config_key]["auroc"].append(get_final_val(df, "test_AUROC_macro"))
            results_by_config[config_key]["steps"].append(df["step"].max() if "step" in df.columns else 0)
            results_by_config[config_key]["config_obj"] = config
            results_by_config[config_key]["script_name"] = script_name
        except Exception as e:
            print(f"Error processing file {metrics_path}: {e}")

    if not results_by_config:
        print("No results found to summarize.")
        return

    summary_rows = []
    print("\n" + "=" * 100)
    print("Ablation / Baseline Results Summary")
    print("=" * 100)
    print(f"{'Method':<16} | {'Mean Acc(%)':<12} | {'Mean F1(%)':<12} | {'Mean mAP(%)':<12} | {'Runs':<5}")
    print("-" * 100)

    for result in sorted(results_by_config.values(), key=lambda x: np.mean(x["scores"]), reverse=True):
        config = result["config_obj"]
        method_name = config.get("method_name", result["script_name"])

        def mean_std(values, pct=True):
            mult = 100.0 if pct else 1.0
            return np.mean(values) * mult, np.std(values) * mult

        mean_acc, std_acc = mean_std(result["scores"])
        mean_prec, std_prec = mean_std(result["precision"])
        mean_rec, std_rec = mean_std(result["recall"])
        mean_f1, std_f1 = mean_std(result["f1"])
        mean_map, std_map = mean_std(result["map"])
        mean_auroc, std_auroc = mean_std(result["auroc"])
        mean_steps = int(np.mean(result["steps"])) if result["steps"] else 0
        num_runs = len(result["scores"])

        print(f"{method_name:<16} | {mean_acc:<12.2f} | {mean_f1:<12.2f} | {mean_map:<12.2f} | {num_runs:<5}")

        row = {
            "method_name": method_name,
            "mean_acc_percent": mean_acc,
            "std_acc": std_acc,
            "mean_Precision_percent": mean_prec,
            "std_Precision": std_prec,
            "mean_Recall_percent": mean_rec,
            "std_Recall": std_rec,
            "mean_F1_percent": mean_f1,
            "std_F1": std_f1,
            "mean_mAP_percent": mean_map,
            "std_mAP": std_map,
            "mean_AUROC_percent": mean_auroc,
            "std_AUROC": std_auroc,
            "mean_steps": mean_steps,
            "num_runs": num_runs,
        }
        for key, val in config.items():
            row[key] = str(val)
        summary_rows.append(row)

    summary_path = os.path.join(output_dir, "ablation_summary.csv")
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    print(f"\nSummary saved to: {summary_path}")
    print("=" * 100 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量运行 CACM 消融及 IRM/V-REx 补充基线")
    parser.add_argument("--num_workers", type=int, default=5)
    parser.add_argument("--runs_per_config", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="final_tests/ablation_baselines")
    parser.add_argument("--gpu_ids", type=str, default="-1")
    parser.add_argument("--data_dir", type=str, default="jamm_dataset/Main_SNR_-15_TestCorr_0.1")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--disable_checkpointing", action="store_true")
    parser.add_argument("--load_n", type=int, default=2000)
    parser.add_argument("--load_percentage", type=float, default=0.2)
    parser.add_argument("--include_full_cacm", action="store_true")
    parser.add_argument("--skip_cacm_ablations", action="store_true")
    parser.add_argument("--skip_invariant", action="store_true")
    parser.add_argument("--skip_irm", action="store_true")
    parser.add_argument("--skip_vrex", action="store_true")
    parser.add_argument("--lambda_irm", type=float, default=1.0)
    parser.add_argument("--lambda_vrex", type=float, default=1.0)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    potential_jobs = []

    if not args.skip_cacm_ablations:
        for config in get_cacm_ablation_configs(include_full=args.include_full_cacm):
            config["output_dir"] = os.path.join(args.output_dir, config["method_name"])
            config["data_dir"] = args.data_dir
            config["batch_size"] = args.batch_size
            config["epochs"] = args.epochs
            config["enable_checkpointing"] = not args.disable_checkpointing
            config["load_n"] = args.load_n
            config["load_percentage"] = args.load_percentage
            for run_id in range(args.runs_per_config):
                potential_jobs.append((config, run_id, "batch_cacm_multiclass.py"))

    if not args.skip_invariant:
        invariant_configs = get_invariant_configs(
            include_irm=not args.skip_irm,
            include_vrex=not args.skip_vrex,
            lambda_irm=args.lambda_irm,
            lambda_vrex=args.lambda_vrex,
        )
        for config in invariant_configs:
            config["output_dir"] = os.path.join(args.output_dir, config["method_name"])
            config["data_dir"] = args.data_dir
            config["batch_size"] = args.batch_size
            config["epochs"] = args.epochs
            config["enable_checkpointing"] = not args.disable_checkpointing
            config["load_n"] = args.load_n
            config["load_percentage"] = args.load_percentage
            for run_id in range(args.runs_per_config):
                potential_jobs.append((config, run_id, "batch_invariant.py"))

    if not potential_jobs:
        print("No tasks to run.")
        sys.exit(0)

    all_jobs_to_run = []
    skipped_job_count = 0
    for job_info in potential_jobs:
        if check_if_job_completed(*job_info):
            skipped_job_count += 1
        else:
            all_jobs_to_run.append(job_info)

    if skipped_job_count > 0:
        print(f"Found and skipped {skipped_job_count} already completed jobs.")

    if not all_jobs_to_run:
        print("All specified experiment runs have already been completed.")
        summarize_results(potential_jobs, args.output_dir)
        sys.exit(0)

    if args.gpu_ids == "-1":
        gpu_ids_list = [i for i in range(args.num_workers)]
    else:
        gpu_ids_list = [int(gid.strip()) for gid in args.gpu_ids.split(",")]

    workers_per_gpu = max(1, args.num_workers // len(gpu_ids_list))
    total_slots = len(gpu_ids_list) * workers_per_gpu

    print(f"Total jobs to run: {len(all_jobs_to_run)}")
    print(f"Available GPUs: {gpu_ids_list}; total parallel slots: {total_slots}")

    with Manager() as manager:
        gpu_queue = manager.Queue()
        for gid in gpu_ids_list:
            for _ in range(workers_per_gpu):
                gpu_queue.put(gid)

        bound_worker = partial(run_experiment_worker_dynamic, gpu_queue=gpu_queue)
        with Pool(processes=total_slots) as pool:
            pool.map(bound_worker, all_jobs_to_run, chunksize=1)

    summarize_results(potential_jobs, args.output_dir)
