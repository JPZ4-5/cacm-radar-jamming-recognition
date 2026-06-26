# batch_cacm_multiclass.py
import os

import timm

import argparse
from datasets.radar_dataset import MulLabelsDataset
from dataloaders import get_loaders
from models import RadarTimmModel, RadarClassifierNew
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from algorithms import CACM_MultiClasses
import shutil
#from pytorch_lightning.profilers import AdvancedProfiler, PyTorchProfiler



# --- 类型转换辅助函数 ---
def str_to_bool(val):
    return val.lower() in ('true', '1')


def str_to_list_str(val):
    if not val: return []
    return [s.strip() for s in val.split(',')]


def str_to_list_int(val):
    if not val: return []
    return [int(s.strip()) for s in val.split(',')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="雷达干扰识别 CACM 单次训练脚本")

    # --- 由批量脚本控制的参数 ---
    parser.add_argument("--run_id", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    # CACM specific
    # --- 修改点 1: 使用 str_to_list_str 来解析 attr_types ---
    parser.add_argument("--attr_types", type=str_to_list_str, required=True)
    parser.add_argument("--lambda_cau", type=float, required=True)
    parser.add_argument("--lambda_ind", type=float, required=True)
    parser.add_argument("--use_eeq", type=str_to_bool, required=True)
    parser.add_argument("--use_econd", type=str_to_bool, required=True)
    parser.add_argument("--gamma", type=float, required=True)
    # 新增的、由外部控制的参数
    parser.add_argument("--domain_names", type=str_to_list_str, required=True)
    parser.add_argument("--attributes_to_load", type=str_to_list_str, required=True)
    parser.add_argument("--train_envs", type=str_to_list_int, required=True)
    parser.add_argument("--val_envs", type=str_to_list_int, required=True)
    parser.add_argument("--test_envs", type=str_to_list_int, required=True)
    parser.add_argument("--e_eq_a_param", type=str_to_list_int, required=True)
    parser.add_argument("--enable_checkpointing", type=str_to_bool, required=True)

    # --- 固定的参数 ---
    parser.add_argument("--data_dir", type=str, default="jamming_dataset/009")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--load_n", type=int, default=1000)
    parser.add_argument("--load_percentage", type=float, default=0.2)
    parser.add_argument("--backbone_type", type=str, default="resnet18")
    parser.add_argument("--weight_decay", type=float, default=0)

    parser.add_argument("--epoch_multiplier", type=int, default=1.6)
    parser.add_argument("--norm_type", type=str, default="log", choices=["log", "linear"])


    args = parser.parse_args()

    try:
        model_cfg = timm.get_pretrained_cfg(args.backbone_type)
        model_input_size = getattr(model_cfg, 'input_size')
        target_resolution = model_input_size[-2:]

    except Exception as e:
        print(f"[Warning] Could not auto-detect input size for '{args.backbone_type}': {e}")
        target_resolution = (224, 224)
        print(f"[Info] Fallback to default resolution: {target_resolution}")

    if 'swin' in args.backbone_type and '256' in args.backbone_type:
        target_resolution = (256, 256)

    dataset = MulLabelsDataset(
        data_dir=args.data_dir,
        domain_names=tuple(args.domain_names),
        attributes_to_load=args.attributes_to_load,
        load_n=args.load_n,
        load_percentage=args.load_percentage,
        target_shape=target_resolution,
        norm_type=args.norm_type,
    )

    steps_per_epoch = int(args.epoch_multiplier * 2 * args.load_n * 1.2 // args.batch_size)

    loaders = get_loaders(
        dataset, train_envs=args.train_envs, batch_size=args.batch_size,
        val_envs=args.val_envs, test_envs=args.test_envs, steps_per_epoch=steps_per_epoch,
    )

    is_transformer = 'swin' in args.backbone_type or 'vit' in args.backbone_type or 'convnext' in args.backbone_type
    current_drop_path = 0.2 if is_transformer else 0.0

    featurizer = RadarTimmModel(
        model_name=args.backbone_type,
        input_shape=dataset.input_shape,
        pretrained=True,
        drop_path_rate=current_drop_path,
    )

    classifier = RadarClassifierNew(
        in_features=featurizer.n_outputs,
        num_classes=dataset.num_classes,
        dropout=args.dropout,
    )

    model = torch.nn.Sequential(featurizer, classifier)

    # --- 配置CACM算法 (使用新的参数) ---
    algorithm = CACM_MultiClasses(
        model=model, num_classes=int(dataset.num_classes),
        lr=args.lr, gamma=args.gamma,
        # --- 修改点 2: 直接传递已解析为列表的 attr_types ---
        attr_types=args.attr_types,
        lambda_causal=args.lambda_cau, lambda_conf=args.lambda_cau,
        lambda_ind=args.lambda_ind, lambda_sel=args.lambda_cau,
        E_eq_A=args.e_eq_a_param,
        E_conditioned=args.use_econd,
        weight_decay=args.weight_decay,
    )

    # --- 配置Logger和Trainer ---
    # --- 修改点 3: 将 attr_types 列表连接成一个字符串用于文件夹命名 ---
    attr_types_str = "-".join(args.attr_types)
    config_str = (
        f"type={attr_types_str}_lambda_cau={args.lambda_cau}_lambda_ind={args.lambda_ind}_eeq={args.e_eq_a_param}_"
        f"econd={args.use_econd}_gamma={args.gamma}_lr={args.lr}_dp={args.dropout}_wd={args.weight_decay}_"
        f"bb={args.backbone_type}"
    )
    run_dir = os.path.join(args.output_dir, f"{config_str}_run{args.run_id}")
    os.makedirs(run_dir, exist_ok=True)
    logger = CSVLogger(save_dir=run_dir, name="", version="")
    #profiler = AdvancedProfiler(dirpath=".", filename="advperf.log")

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(run_dir, "checkpoints"),
        filename="{epoch}-{step}-{val_acc:.4f}",
        monitor="val_acc",                  # 推荐监控 val_acc
        mode="max",                         # 越大越好
        save_top_k=1,                       # 只存最好的
        save_last=True,                     # 同时存最后一个 (用于对比)
    )

    early_stop_callback = EarlyStopping(
        monitor="val_acc",     # 监控泛化 Loss
        mode="max",             # 越小越好
        patience=8,             # 忍耐多少个 Epoch？现在 1 Epoch ≈ 15 Steps。
                                # patience=6 意味着容忍 6*15=90 steps 不下降。
                                # 结合你的曲线，Val Loss 在 100 step 后上升，90 step 的缓冲足够确认过拟合了。
        min_delta=0.00,         # 只有变化超过这个值才算改进
        verbose=True            # 触发早停时打印日志
    )

    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu",
        max_epochs=args.epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        enable_checkpointing=args.enable_checkpointing,
        enable_progress_bar=True,
        enable_model_summary=False,
        precision="16-mixed",
        #profiler=profiler
    )

    # --- 训练和测试 ---
    trainer.fit(algorithm, loaders['train_loaders'], loaders['val_loaders'])
    if 'test_loaders' in loaders:
        ckpt_path = 'best' if args.enable_checkpointing else 'last'
        trainer.test(dataloaders=loaders['test_loaders'], ckpt_path=ckpt_path)

    # 只有在启用了 checkpointing 的情况下，才会创建该文件夹
    # if args.enable_checkpointing:
    #     checkpoints_dir = os.path.join(run_dir, "checkpoints")
    #     # 检查文件夹是否存在，以避免在不存在时发生错误
    #     if os.path.exists(checkpoints_dir) and os.path.isdir(checkpoints_dir):
    #         print(f"训练和测试完成，正在删除文件夹: {checkpoints_dir}")
    #         try:
    #             shutil.rmtree(checkpoints_dir)
    #             print("删除成功。")
    #         except OSError as e:
    #             print(f"删除失败: {e.strerror}")
