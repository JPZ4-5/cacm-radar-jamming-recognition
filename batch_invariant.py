# batch_invariant.py
import os


import argparse
import timm
import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping

from datasets.radar_dataset import MulLabelsDataset
from dataloaders import get_loaders
from models import RadarTimmModel, RadarClassifierNew
from algorithms import IRM, VREx


def str_to_bool(val):
    return val.lower() in ('true', '1')


def str_to_list_str(val):
    if not val:
        return []
    return [s.strip() for s in val.split(',')]


def str_to_list_int(val):
    if not val:
        return []
    return [int(s.strip()) for s in val.split(',')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="雷达干扰识别 IRM / V-REx 基线训练脚本")
    parser.add_argument("--run_id", type=int, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--algorithm_name", type=str, required=True, choices=["irm", "vrex"])
    parser.add_argument("--domain_names", type=str_to_list_str, required=True)
    parser.add_argument("--train_envs", type=str_to_list_int, required=True)
    parser.add_argument("--val_envs", type=str_to_list_int, required=True)
    parser.add_argument("--test_envs", type=str_to_list_int, required=True)
    parser.add_argument("--enable_checkpointing", type=str_to_bool, required=True)
    parser.add_argument("--data_dir", type=str, default="jamming_dataset/009")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--load_n", type=int, default=1000)
    parser.add_argument("--load_percentage", type=float, default=0.2)
    parser.add_argument("--epoch_multiplier", type=int, default=1.6)
    parser.add_argument("--norm_type", type=str, default="log", choices=["log", "linear"])
    parser.add_argument("--backbone_type", type=str, default="resnet18")
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--lambda_irm", type=float, default=1.0)
    parser.add_argument("--lambda_vrex", type=float, default=1.0)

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
        load_n=args.load_n,
        load_percentage=args.load_percentage,
        target_shape=target_resolution,
        norm_type=args.norm_type,
    )

    steps_per_epoch = int(args.epoch_multiplier * 2 * args.load_n * 1.2 // args.batch_size)

    loaders = get_loaders(
        dataset, train_envs=args.train_envs, batch_size=args.batch_size,
        val_envs=args.val_envs, test_envs=args.test_envs,
        steps_per_epoch=steps_per_epoch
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

    if args.algorithm_name == "irm":
        algorithm = IRM(
            model=model,
            num_classes=int(dataset.num_classes),
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_irm=args.lambda_irm,
        )
        penalty_value = args.lambda_irm
    else:
        algorithm = VREx(
            model=model,
            num_classes=int(dataset.num_classes),
            lr=args.lr,
            weight_decay=args.weight_decay,
            lambda_vrex=args.lambda_vrex,
        )
        penalty_value = args.lambda_vrex

    run_dir = os.path.join(
        args.output_dir,
        f"{args.algorithm_name.upper()}_lambda={penalty_value}_lr={args.lr}_dp={args.dropout}_"
        f"wd={args.weight_decay}_bb={args.backbone_type}_run{args.run_id}"
    )
    os.makedirs(run_dir, exist_ok=True)
    logger = CSVLogger(save_dir=run_dir, name="", version="")

    checkpoint_callback = ModelCheckpoint(
        dirpath=os.path.join(run_dir, "checkpoints"),
        filename="{epoch}-{step}-{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=True,
    )

    early_stop_callback = EarlyStopping(
        monitor="val_acc",
        mode="max",
        patience=8,
        min_delta=0.00,
        verbose=True
    )

    trainer = pl.Trainer(
        devices=1,
        accelerator="gpu",
        max_epochs=args.epochs,
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback],
        enable_checkpointing=args.enable_checkpointing,
        enable_progress_bar=True,
        enable_model_summary=False,
        precision="16-mixed",
    )

    trainer.fit(algorithm, loaders['train_loaders'], loaders['val_loaders'])
    if 'test_loaders' in loaders:
        ckpt_path = 'best' if args.enable_checkpointing else 'last'
        trainer.test(dataloaders=loaders['test_loaders'], ckpt_path=ckpt_path)

