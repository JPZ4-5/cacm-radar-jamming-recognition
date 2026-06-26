import torch
import torch.nn as nn
from torch.nn import functional as F
from .regularization import Regularizer
from .base_algorithm import BaseLightningModuleWithMetrics
import os
import numpy as np

# 从 torchmetrics 导入多标签专用指标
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
    ExactMatch,
    ROC,
)


class CACM_MultiClasses(BaseLightningModuleWithMetrics):
    """
    Causally Adaptive Constraint Minimization (CACM) 算法的多任务/多标签适配版本。

    该类使用 BCEWithLogitsLoss 进行训练，并在验证和测试阶段计算
    Precision, Recall, F1-Score, 和 Cohen's Kappa 指标。
    """

    def __init__(
            self,
            model,
            num_classes: int,
            label_names: list[str] = None,
            optimizer="AdamW",
            lr=1e-3,
            weight_decay=0.0,
            betas=(0.9, 0.999),
            momentum=0.9,
            kernel_type="gaussian",
            ci_test="mmd",
            attr_types=None,
            E_conditioned=True,
            E_eq_A=[],
            gamma=1e-6,
            lambda_causal=1.0,
            lambda_conf=1.0,
            lambda_ind=1.0,
            lambda_sel=1.0,
    ):
        """
        初始化多任务CACM算法。

        :param model: torch.nn.Sequential(featurizer, classifier) 格式的模型。
        :param num_classes: 数据集中的总标签数，对于指标计算至关重要。
        :param optimizer, lr, ...: 其他训练和CACM正则化参数。
        """
        super().__init__(model=model, num_classes=num_classes, label_names=label_names, optimizer=optimizer,
                         lr=lr, weight_decay=weight_decay, betas=betas, momentum=momentum)

        self.save_hyperparameters(ignore=['model'])  # 忽略模型，避免保存整个模型到hparams文件

        self.CACMRegularizer = Regularizer(E_conditioned, ci_test, kernel_type, gamma)

        self.attr_types = attr_types
        self.E_eq_A = E_eq_A
        self.lambda_causal = lambda_causal
        self.lambda_conf = lambda_conf
        self.lambda_ind = lambda_ind
        self.lambda_sel = lambda_sel
        self.num_classes = num_classes

        if isinstance(self.model, nn.Sequential):
            self.featurizer = self.model[0]
            self.classifier = self.model[1]
        else:
            raise ValueError("Model must be a nn.Sequential")


    def training_step(self, train_batch, batch_idx):
        """
        Override `training_step` from PredictionAlgorithm class for CACM-specific training loop.

        """

        minibatches = train_batch

        objective = 0
        penalty_causal, penalty_conf, penalty_ind, penalty_sel = 0, 0, 0, 0
        nmb = len(minibatches)

        features = [self.featurizer(xi) for xi, _, _ in minibatches]
        classifs = [self.classifier(fi) for fi in features]
        targets = [torch.argmax(yi, dim=1) for _, yi, _ in minibatches]

        for i in range(nmb):
            objective += F.cross_entropy(classifs[i], targets[i])
            targets[i] = targets[i].int()

        objective /= nmb
        loss = objective

        if self.attr_types is not None:
            for attr_type_idx, attr_type in enumerate(self.attr_types):
                attribute_labels = [
                    ai for _, _, ai in minibatches
                ]  # [(batch_size, num_attrs)_1, batch_size, num_attrs)_2, ..., (batch_size, num_attrs)_(num_environments)]

                E_eq_A_attr = attr_type_idx in self.E_eq_A

                # Acause regularization
                if attr_type == "causal":
                    penalty_causal += self.CACMRegularizer.conditional_reg(
                        classifs, [a[:, attr_type_idx] for a in attribute_labels], [targets], nmb, E_eq_A_attr, True
                    ) / self.num_classes

                # Aconf regularization
                elif attr_type == "conf":
                    penalty_conf += self.CACMRegularizer.unconditional_reg(
                        classifs, [a[:, attr_type_idx] for a in attribute_labels], nmb, E_eq_A_attr, True
                    ) / self.num_classes

                # Aind regularization
                elif attr_type == "ind":
                    penalty_ind += self.CACMRegularizer.unconditional_reg(
                        classifs, [a[:, attr_type_idx] for a in attribute_labels], nmb, E_eq_A_attr, True
                    ) / self.num_classes

                # Asel regularization
                elif attr_type == "sel":
                    penalty_sel += self.CACMRegularizer.conditional_reg(
                        classifs, [a[:, attr_type_idx] for a in attribute_labels], [targets], nmb, E_eq_A_attr, True
                    ) / self.num_classes

            if nmb > 1:
                penalty_causal /= nmb * (nmb - 1) / 2
                penalty_conf /= nmb * (nmb - 1) / 2
                penalty_ind /= nmb * (nmb - 1) / 2
                penalty_sel /= nmb * (nmb - 1) / 2

            # Compile loss
            loss += self.lambda_causal * penalty_causal
            loss += self.lambda_conf * penalty_conf
            loss += self.lambda_ind * penalty_ind
            loss += self.lambda_sel * penalty_sel

            if torch.is_tensor(penalty_causal):
                penalty_causal = penalty_causal.item()
                self.log("penalty_causal", penalty_causal, on_step=False, on_epoch=True, prog_bar=True)
            if torch.is_tensor(penalty_conf):
                penalty_conf = penalty_conf.item()
                self.log("penalty_conf", penalty_conf, on_step=False, on_epoch=True, prog_bar=True)
            if torch.is_tensor(penalty_ind):
                penalty_ind = penalty_ind.item()
                self.log("penalty_ind", penalty_ind, on_step=False, on_epoch=True, prog_bar=True)
            if torch.is_tensor(penalty_sel):
                penalty_sel = penalty_sel.item()
                self.log("penalty_sel", penalty_sel, on_step=False, on_epoch=True, prog_bar=True)

        elif self.graph is not None:
            pass  # TODO

        else:
            raise ValueError("No attribute types or graph provided.")

        all_logits = torch.cat(classifs)
        all_targets = torch.cat(targets).int()
        self.train_accuracy.update(all_logits, all_targets)

        metrics = {"train_acc": self.train_accuracy, "train_loss": loss}
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return loss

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

