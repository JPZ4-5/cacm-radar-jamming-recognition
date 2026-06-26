# new_base_module.py

import torch
import torch.nn as nn
from torch.nn import functional as F
import pytorch_lightning as pl
import os
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# 从 torchmetrics 导入多类分类任务所需的指标
from torchmetrics.classification import (
    Accuracy,
    Precision,
    Recall,
    F1Score,
    AveragePrecision,
    AUROC,
    ConfusionMatrix,
    HammingDistance,
    JaccardIndex,
    ROC,
)


class BaseLightningModuleWithMetrics(pl.LightningModule):
    """
    一个基础的 PyTorch Lightning 模块，集成了全面的多分类评估指标和灵活的优化器配置。

    该类旨在作为其他算法（如 ERM, CACM）的基类，以减少代码重复。
    它处理了所有通用的评估逻辑 (validation, test) 和结果记录 (logging, saving artifacts)。
    子类只需要实现它们自己独特的 `__init__` (部分) 和 `training_step` 逻辑。
    """

    def __init__(self, model, num_classes: int, label_names: list[str] = None, optimizer="Adam", lr=1e-3,
                 weight_decay=1e-2, betas=(0.9, 0.999), momentum=0.9):
        """
        初始化基础模块。

        :param model: torch.nn.Sequential(featurizer, classifier) 格式的模型。
        :param num_classes: 数据集中的总类别数。
        :param label_names: 每个类别的名称列表。
        :param optimizer: 优化算法，支持 "Adam", "AdamW", "SGD"。
        :param lr: 学习率。
        :param weight_decay: 优化器的权重衰减。
        :param betas: Adam/AdamW 的配置参数 (beta1, beta2)。
        :param momentum: SGD 优化器的动量值。
        """
        super().__init__()

        self.model = model
        self.optimizer = optimizer
        self.lr = lr
        self.weight_decay = weight_decay
        self.betas = betas
        self.momentum = momentum
        self.num_classes = num_classes
        self.label_names = label_names if label_names else [f"class_{i}" for i in range(num_classes)]
        if len(self.label_names) != num_classes:
            raise ValueError("label_names length must be equal to num_classes")

        # --- 验证参数 ---
        if self.num_classes <= 1:
            raise ValueError("num_classes must be greater than 1 for multi-class classification.")

        # --- 初始化 torchmetrics 指标 ---
        # 训练和验证集指标
        self.train_accuracy = Accuracy(task="multiclass", num_classes=self.num_classes, average="micro")
        self.val_accuracy = Accuracy(task="multiclass", num_classes=self.num_classes, average="micro")

        # 测试集指标 (使用 ModuleDict 便于管理和遍历)
        self.test_metrics = nn.ModuleDict({
            'acc': Accuracy(task="multiclass", num_classes=self.num_classes, average="micro"),
            'Precision_macro': Precision(task="multiclass", num_classes=self.num_classes, average='macro'),
            'Recall_macro': Recall(task="multiclass", num_classes=self.num_classes, average='macro'),
            'F1_macro': F1Score(task="multiclass", num_classes=self.num_classes, average='macro'),
            'mAP': AveragePrecision(task="multiclass", num_classes=self.num_classes, average='macro'),
            'AUROC_macro': AUROC(task="multiclass", num_classes=self.num_classes, average='macro'),
            'HammingDistance': HammingDistance(task="multiclass", num_classes=self.num_classes),
            'JaccardIndex_macro': JaccardIndex(task="multiclass", num_classes=self.num_classes, average='macro'),
        })
        # 用于计算每个类别AP、混淆矩阵和ROC曲线的特殊指标
        self.test_ap_per_class = AveragePrecision(task="multiclass", num_classes=self.num_classes, average=None)
        self.test_conf_matrix = ConfusionMatrix(task="multiclass", num_classes=self.num_classes)
        self.test_roc_curve = ROC(task="multiclass", num_classes=self.num_classes)

    def training_step(self, train_batch, batch_idx):
        """
        训练步骤的占位符。
        子类必须重写此方法以实现其特定的训练逻辑。
        """
        raise NotImplementedError("Subclasses must implement the `training_step` method.")

    def _shared_eval_step(self, batch):
        """
        一个共享的评估步骤，用于 validation_step 和 test_step。
        返回 logits 和 labels 以供子方法使用。
        """
        if isinstance(batch[0], list):
            x = torch.cat([x for x, _, _ in batch])
            y = torch.cat([torch.argmax(y, dim=1) for _, y, _ in batch])
        else:
            x, y = batch[0], torch.argmax(batch[1], dim=1)

        logits = self.model(x)
        loss = F.cross_entropy(logits, y)

        return loss, logits, y

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        """执行验证步骤并记录所有指标。"""
        loss, logits, targets = self._shared_eval_step(batch)
        self.val_accuracy.update(logits, targets)
        metrics = {"val_acc": self.val_accuracy, "val_loss": loss}
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        """执行测试步骤并记录所有指标。"""
        loss, logits, targets = self._shared_eval_step(batch)

        # 更新所有测试指标的状态
        for metric in self.test_metrics.values():
            metric.update(logits, targets)

        self.test_ap_per_class.update(logits, targets)
        self.test_conf_matrix.update(logits, targets)
        self.test_roc_curve.update(logits, targets)

        # 在step中只记录loss
        self.log("test_loss", loss)

    def on_test_epoch_end(self):
        """在测试 epoch 结束时，计算所有指标并将它们全部记录到 logger。"""
        log_payload = {}

        # 1. 计算并收集所有标量指标
        for name, metric in self.test_metrics.items():
            log_payload[f"test_{name}"] = metric.compute()
            metric.reset()

        # 2. 计算并收集 AP per class
        ap_per_class = self.test_ap_per_class.compute()
        for i, ap in enumerate(ap_per_class):
            log_payload[f"test_AP_{self.label_names[i]}"] = ap
        self.test_ap_per_class.reset()

        # 3. 一次性记录所有标量指标到 logger
        self.log_dict(log_payload, sync_dist=True)
        print("\n[INFO] All scalar test metrics have been logged.")

        # 4. 将混淆矩阵作为文件保存
        conf_matrix = self.test_conf_matrix.compute().cpu().numpy()
        self.test_conf_matrix.reset()
        if self.trainer.log_dir:
            cm_save_path = os.path.join(self.trainer.log_dir, "test_confusion_matrix.npy")
            np.save(cm_save_path, conf_matrix)
            print(f"[INFO] Confusion matrix saved to: {cm_save_path}")
            # 同时打印到控制台
            print("\n--- Confusion Matrix ---")
            print(conf_matrix)

        # 5. 将 ROC 数据作为文件保存
        fprs, tprs, thresholds_list = self.test_roc_curve.compute()
        self.test_roc_curve.reset()
        if self.trainer.log_dir:
            roc_save_path = os.path.join(self.trainer.log_dir, "test_roc_data.pt")
            roc_to_save = {
                self.label_names[i]: {
                    'fpr': fpr.cpu().numpy(),
                    'tpr': tpr.cpu().numpy(),
                    'thresholds': thresholds.cpu().numpy()
                } for i, (fpr, tpr, thresholds) in enumerate(zip(fprs, tprs, thresholds_list))
            }
            torch.save(roc_to_save, roc_save_path)
            print(f"[INFO] ROC curve data saved to: {roc_save_path}")

    def configure_optimizers(self):
        """
        根据初始化时传入的参数，配置并返回优化器。
        新增了 AdamW 和 RMSprop 选项。
        """
        optimizer_name = self.optimizer.lower()
        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                betas=self.betas
            )
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                betas=self.betas
            )
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                momentum=self.momentum
            )
        else:
            raise ValueError(f"Optimizer '{self.optimizer}' is not supported. Please choose from 'Adam', 'AdamW', 'SGD'.")


        total_steps = self.trainer.estimated_stepping_batches
        if total_steps is None or not isinstance(total_steps, (int, float)) or total_steps == float('inf'):
            raise RuntimeError(
                f"Unable to calculate total_steps (got {total_steps}). "
                "The OneCycleLR/CosineAnnealingLR scheduler requires a finite number of steps. "
                "Please make sure to set `max_epochs` in the Trainer."
            )
        warmup_steps = int(0.15 * total_steps)

        schedulers = []

        scheduler1 = LinearLR(
            optimizer,
            start_factor=0.01,  # 从 1% 的学习率开始
            end_factor=1.0,
            total_iters=warmup_steps
        )
        schedulers.append(scheduler1)

        scheduler2 = CosineAnnealingLR(
            optimizer,
            T_max=(total_steps - warmup_steps)
        )
        schedulers.append(scheduler2)

        # 串联两个调度器
        combined_scheduler = SequentialLR(
            optimizer,
            schedulers=schedulers,
            milestones=[warmup_steps]
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": combined_scheduler,
                "interval": "step",  # 指示 PL 每个 epoch 更新一次学习率
                "frequency": 1,
                # "monitor": "val_loss",  # 可选，用于 ReduceLROnPlateau 等，这里虽没用到但保留好习惯
            },
        }
