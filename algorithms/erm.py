import torch
from torch.nn import functional as F
from .base_algorithm import BaseLightningModuleWithMetrics


class ERM(BaseLightningModuleWithMetrics):
    """
    集成了详细统计指标的经验风险最小化（ERM）算法。

    该类使用 CrossEntropyLoss 进行训练，并在验证和测试阶段计算
    Accuracy, Precision, Recall, F1-Score, mAP, AUROC 等一系列详尽的指标。
    其评估和日志记录逻辑与 CACM_MultiLabels 类保持一致。
    """

    def __init__(self, model, num_classes: int, label_names: list[str] = None, optimizer="AdamW", lr=1e-3,
                 weight_decay=0.0, betas=(0.9, 0.999), momentum=0.9):
        """
        初始化 ERM 算法。

        :param model: torch.nn.Sequential(featurizer, classifier) 格式的模型。
        :param num_classes: 数据集中的总类别数，对于指标计算至关重要。
        :param label_names: 每个类别的名称列表，用于日志记录和文件保存。
        :param optimizer: 优化算法，支持 "Adam" 和 "SGD"。
        :param lr: 学习率。
        :param weight_decay: 优化器的权重衰减。
        :param betas: Adam 的配置参数 (beta1, beta2)。
        :param momentum: SGD 优化器的动量值。
        """

        super().__init__(model=model, num_classes=num_classes, label_names=label_names, optimizer=optimizer,
                             lr=lr, weight_decay=weight_decay, betas=betas, momentum=momentum)
        self.save_hyperparameters(ignore=['model'])  # 忽略模型，避免保存整个模型到hparams文件

        self.num_classes = num_classes
        self.label_names = label_names if label_names else [f"class_{i}" for i in range(num_classes)]
        if len(self.label_names) != num_classes:
            raise ValueError("label_names length must be equal to num_classes")

    def training_step(self, train_batch, batch_idx):
        """
        为ERM训练循环重写 `training_step` 方法。
        """
        # ERM 假设所有环境的数据被合并在一起进行训练
        x = torch.cat([x for x, _, _ in train_batch])
        y = torch.cat([torch.argmax(y, dim=1) for _, y, _ in train_batch])

        out = self.model(x)
        loss = F.cross_entropy(out, y)

        # 使用 torchmetrics 更新准确率
        self.train_accuracy.update(out, y)

        metrics = {"train_acc": self.train_accuracy, "train_loss": loss}
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)

        return loss
