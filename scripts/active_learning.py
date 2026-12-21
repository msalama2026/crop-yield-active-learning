"""
Uncertainty sampling, adaptive confidence threshold decay, and multi-task
loss implementation matching Equations (3)-(7) in the manuscript.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_uncertainty_metrics(probs: torch.Tensor, eps: float = 1e-8) -> Dict[str, torch.Tensor]:
    """
    Equations (4)-(6):
      lc_i = 1 - max_j p(y_i = j | x_i; W)
      ms_i = p(y_i = j1 | x_i; W) - p(y_i = j2 | x_i; W)
      en_i = -sum_j p(y_i = j | x_i; W) log p(y_i = j | x_i; W)
    """
    probs_clamped = probs.clamp(min=eps, max=1.0)
    top2 = torch.topk(probs_clamped, k=min(2, probs_clamped.size(-1)), dim=-1).values
    least_confidence = 1.0 - top2[:, 0]
    margin = top2[:, 0] - (top2[:, 1] if top2.size(-1) > 1 else 0.0)
    entropy = -(probs_clamped * torch.log(probs_clamped)).sum(dim=-1)
    return {
        "least_confidence": least_confidence,
        "margin": margin,
        "entropy": entropy,
    }


def adaptive_entropy_threshold(
    iteration: int,
    total_iterations: int,
    delta_min: float = 0.15,
    delta_max: float = 0.80,
    gamma: float = 1.5,
) -> float:
    """
    Equation (7):
      delta(t) = delta_min + (delta_max - delta_min) * (1 - t / T)^gamma
    """
    t_norm = min(max(iteration / max(total_iterations, 1), 0.0), 1.0)
    return delta_min + (delta_max - delta_min) * ((1.0 - t_norm) ** gamma)


def select_query_indices(
    probs: torch.Tensor,
    query_size: int,
    strategy: str = "entropy",
) -> torch.Tensor:
    """Selects indices of the most informative unlabeled samples."""
    query_size = min(query_size, probs.size(0))
    if query_size <= 0:
        return torch.empty(0, dtype=torch.long)

    if strategy == "random":
        return torch.randperm(probs.size(0))[:query_size]

    metrics = compute_uncertainty_metrics(probs)
    if strategy == "entropy":
        scores = metrics["entropy"]
        return torch.topk(scores, k=query_size, largest=True).indices
    if strategy == "least_confidence":
        scores = metrics["least_confidence"]
        return torch.topk(scores, k=query_size, largest=True).indices
    if strategy == "margin":
        scores = metrics["margin"]
        return torch.topk(scores, k=query_size, largest=False).indices
    raise ValueError(f"Unknown active learning strategy: {strategy}")


def multitask_loss(
    cls_logits: torch.Tensor,
    yield_pred: torch.Tensor,
    cls_targets: torch.Tensor,
    yield_targets: torch.Tensor,
    reg_mask: torch.Tensor,
    lambda_reg: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Equation (3):
      L(W) = - (1/N) sum_i sum_j I(y_i=j) log p(y_i=j|x_i;W)
             + (lambda/N) sum_i (r_i - r_hat_i)^2 * p(y_i|x_i;W) * mask_i
    """
    n_eff = max(cls_logits.size(0), 1)
    log_probs = F.log_softmax(cls_logits, dim=-1)
    probs = log_probs.exp()
    cls_loss = F.nll_loss(log_probs, cls_targets, reduction="mean")

    target_probs = probs.gather(dim=1, index=cls_targets.unsqueeze(1)).squeeze(1).detach()
    sq_err = (yield_targets - yield_pred) ** 2
    weighted_sq_err = sq_err * target_probs * reg_mask.float()
    reg_loss = weighted_sq_err.sum() / n_eff

    total_loss = cls_loss + lambda_reg * reg_loss
    return total_loss, cls_loss, reg_loss


@torch.no_grad()
def generate_pseudo_labels(
    model: nn.Module,
    sentinel2: torch.Tensor,
    era5: torch.Tensor,
    delta_t: float,
    tau_reg: float = 0.05,
    mc_passes: int = 5,
) -> Dict[str, torch.Tensor]:
    """
    Phase 1 (Pseudo-Labeling Phase):
      Uses MC-dropout forward passes to estimate predictive probability entropy
      and yield prediction variance. Retains classification pseudo-labels when
      entropy < delta_t and enables regression loss only when variance < tau_reg.
    """
    was_training = model.training
    # Enable dropout layers for stochastic variance estimation while freezing weights
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    probs_list = []
    yield_list = []
    for _ in range(max(mc_passes, 1)):
        logits, y_hat, _ = model(sentinel2, era5)
        probs_list.append(F.softmax(logits, dim=-1))
        yield_list.append(y_hat)

    mean_probs = torch.stack(probs_list, dim=0).mean(dim=0)
    mean_yield = torch.stack(yield_list, dim=0).mean(dim=0)
    yield_var = (
        torch.stack(yield_list, dim=0).var(dim=0, unbiased=False)
        if len(yield_list) > 1
        else torch.zeros_like(mean_yield)
    )

    unc = compute_uncertainty_metrics(mean_probs)
    cls_accept_mask = unc["entropy"] < delta_t
    reg_accept_mask = cls_accept_mask & (yield_var < tau_reg)
    pseudo_cls = mean_probs.argmax(dim=-1)

    if was_training:
        model.train()

    return {
        "mean_probs": mean_probs,
        "entropy": unc["entropy"],
        "pseudo_cls": pseudo_cls,
        "pseudo_yield": mean_yield,
        "yield_var": yield_var,
        "cls_accept_mask": cls_accept_mask,
        "reg_accept_mask": reg_accept_mask,
    }
