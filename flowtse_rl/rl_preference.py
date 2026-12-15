"""Forward-process objectives for conditional flow matching (noise at t=0)."""
import torch
from torch.nn import functional as F

from .rl import masked_mean


def preference_advantages(scores, margin, scale=None):
    """AdvantageFlow Eq. 6 and the per-prompt rollout regularization."""
    centered = scores - scores.mean(dim=1, keepdim=True)
    if scale is None:
        scale = centered.square().mean().sqrt()
    scale = scale.clamp_min(1e-8)
    advantage = (centered / scale).clamp(-1, 1)
    gamma = advantage.abs().amax(dim=1, keepdim=True).expand_as(advantage) + margin
    return advantage.flatten(), gamma.flatten()


def advantageflow_loss(policy, old, reference, target_velocity, time, lengths,
                       advantage, rollout_weight, reference_weight,
                       sample_weights=None, loss_scale=1.0):
    # x_clean = x_t + (1-t) * v in our time convention. The x_t term
    # cancels, so all three clean prediction distances reduce to these terms.
    clean_scale = (1 - time).square()
    data = masked_mean((policy.float() - target_velocity).square(), lengths)
    keep_rollout = masked_mean((policy.float() - old.float()).square(), lengths)
    keep_reference = masked_mean((policy.float() - reference.float()).square(), lengths)
    values = clean_scale * (advantage * data + rollout_weight * keep_rollout
                            + reference_weight * keep_reference)
    if sample_weights is not None:
        values = values * sample_weights
    return values.mean() * loss_scale


def flow_dpo_loss(policy, reference, target_velocity, lengths, beta):
    """Pairs are interleaved winner, loser; velocity MSE approximates NLL."""
    policy_error = masked_mean((policy.float() - target_velocity).square(), lengths)
    reference_error = masked_mean((reference.float() - target_velocity).square(), lengths)
    relative_error = (policy_error - reference_error).reshape(-1, 2)
    logits = beta * (relative_error[:, 1] - relative_error[:, 0])
    return -F.logsigmoid(logits).mean(), logits.detach()
