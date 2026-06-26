import torch
from torch.nn import functional as F

from .base_algorithm import BaseLightningModuleWithMetrics


class IRM(BaseLightningModuleWithMetrics):
    """
    Invariant Risk Minimization baseline for multi-environment radar jamming
    recognition.  The validation/test logic is inherited from the same base
    module used by ERM and CACM; only the training objective is changed.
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
        lambda_irm=1.0,
    ):
        super().__init__(
            model=model,
            num_classes=num_classes,
            label_names=label_names,
            optimizer=optimizer,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            momentum=momentum,
        )
        self.save_hyperparameters(ignore=["model"])
        self.lambda_irm = lambda_irm

    def _irm_penalty(self, logits, targets):
        scale = torch.tensor(1.0, device=logits.device, requires_grad=True)
        loss = F.cross_entropy(logits * scale, targets)
        grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
        return torch.sum(grad ** 2)

    def training_step(self, train_batch, batch_idx):
        env_losses = []
        env_penalties = []
        all_logits = []
        all_targets = []

        for x, y, _ in train_batch:
            targets = torch.argmax(y, dim=1)
            logits = self.model(x)
            env_losses.append(F.cross_entropy(logits, targets))
            env_penalties.append(self._irm_penalty(logits, targets))
            all_logits.append(logits)
            all_targets.append(targets)

        objective = torch.stack(env_losses).mean()
        penalty = torch.stack(env_penalties).mean()
        loss = objective + self.lambda_irm * penalty

        self.train_accuracy.update(torch.cat(all_logits), torch.cat(all_targets))
        metrics = {
            "train_acc": self.train_accuracy,
            "train_loss": loss,
            "train_nll": objective,
            "irm_penalty": penalty,
        }
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return loss


class VREx(BaseLightningModuleWithMetrics):
    """
    Variance Risk Extrapolation baseline.  It penalizes the variance of
    per-environment risks while keeping the same model, data, optimizer,
    validation and test pipeline as ERM.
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
        lambda_vrex=1.0,
    ):
        super().__init__(
            model=model,
            num_classes=num_classes,
            label_names=label_names,
            optimizer=optimizer,
            lr=lr,
            weight_decay=weight_decay,
            betas=betas,
            momentum=momentum,
        )
        self.save_hyperparameters(ignore=["model"])
        self.lambda_vrex = lambda_vrex

    def training_step(self, train_batch, batch_idx):
        env_losses = []
        all_logits = []
        all_targets = []

        for x, y, _ in train_batch:
            targets = torch.argmax(y, dim=1)
            logits = self.model(x)
            env_losses.append(F.cross_entropy(logits, targets))
            all_logits.append(logits)
            all_targets.append(targets)

        risks = torch.stack(env_losses)
        objective = risks.mean()
        penalty = risks.var(unbiased=False)
        loss = objective + self.lambda_vrex * penalty

        self.train_accuracy.update(torch.cat(all_logits), torch.cat(all_targets))
        metrics = {
            "train_acc": self.train_accuracy,
            "train_loss": loss,
            "train_nll": objective,
            "vrex_penalty": penalty,
        }
        self.log_dict(metrics, on_step=False, on_epoch=True, prog_bar=True)
        return loss
