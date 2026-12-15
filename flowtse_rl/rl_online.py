"""Full-parameter online RL with a fixed SFT teacher.

Methods: GRPO, online best/worst Flow-DPO, and two reward-filtered regression methods
(Best-of-N and reward-weighted flow matching) that regress the policy onto its own
high-reward endpoints with conditional flow matching, anchored to the frozen SFT.
"""
import torch

from .rl import Transition, group_advantages, grpo_loss, masked_mean
from .rl_distributed import reward_groups
from .rl_training import combine_rewards, reward_names
from train_rl_alternatives import (autocast, collect_scores, draw_training_inputs, flow_dpo_update,
                                   select_pairs)


def record_dispersion(totals, raw, finite, valid, combined, advantage, scales):
    """Checkpoint compact sufficient statistics once per draw, including rejected groups."""
    finite_scores = combined[finite].double()
    components = raw.reshape(*combined.shape, -1)[finite].double()
    std = components.std(1, unbiased=False)
    z = advantage[valid].flatten().double()
    totals['drawn_groups'] = totals.get('drawn_groups', 0) + len(finite)
    for name, value in [('invalid_groups', (~finite).sum()), ('tied_groups', (finite & ~valid).sum()),
                        ('valid_groups', valid.sum()), ('combined_within_std_sum', finite_scores.std(1, unbiased=False).sum() if len(finite_scores) else 0.),
                        ('advantage_sum', z.sum()), ('advantage_sq_sum', z.square().sum()),
                        ('advantage_count', len(z))]:
        totals[name] = totals.get(name, 0) + (value.item() if torch.is_tensor(value) else value)
    edges = [-2.,-1.,-.5,0.,.5,1.,2.]
    totals['advantage_bin_upper_exclusive'] = edges
    counts = torch.bucketize(z, z.new_tensor(edges), right=True).bincount(minlength=len(edges)+1)
    for name, values in [('component_within_std_sum', std.sum(0)),
                         ('component_std_over_scale_sum', (std/scales).sum(0)),
                         ('advantage_histogram', counts)]:
        previous = totals.get(name, [0] * len(values))
        totals[name] = [a+b for a,b in zip(previous, values.tolist())]


def draw(system, dataset, client, settings, seed, scales, weights):
    alt,rl = settings['alternative'],settings['rl']
    width = alt['candidate_microbatch']
    # Keep sampler and GRPO replay GEMM batch shapes identical, also with rejected groups.
    def policy(*args):
        return torch.cat([system.model(*(v[i:i+width] for v in args)) for i in range(0,len(args[0]),width)])
    target, cond, rows, indices, transitions = collect_scores(system, policy, dataset, client, settings, seed,
        alt['vocoder_batch'], return_transitions=True)
    raw,finite = reward_groups(rows,rl['prompts_per_batch'],rl['group_size'],target.device,reward_names(settings['reward']))
    raw = raw.masked_fill(~finite.repeat_interleave(rl['group_size'])[:,None],0.)
    combined = combine_rewards(raw,scales,weights).reshape(len(indices),rl['group_size'])
    valid = finite & ((combined.amax(1)-combined.amin(1)) > 1e-6)
    advantage,_ = group_advantages(combined)
    return target,cond,transitions,raw,finite,valid,combined,advantage


def grpo_update(model, reference, conditions, transitions, advantage, valid, optimizer, parameters, settings,
                on_policy, initial):
    rl = settings['rl']
    batch = advantage.numel()
    width = settings['alternative']['candidate_microbatch']
    mask = valid.repeat_interleave(advantage.size(1))
    advantage = advantage.flatten()
    count = int(mask.sum())
    optimizer.zero_grad(set_to_none=True)
    total_loss = advantage.new_zeros(())
    kl = delta = clipped = 0.
    for i in range(0, batch, width):
        ix = slice(i,i+width)
        if not mask[ix].any():
            continue
        records = [Transition(t.state[ix], t.action[ix], t.time[ix], t.dt, t.old_log_density[ix]) for t in transitions]
        with autocast():
            loss, stats = grpo_loss(model, records, advantage[ix], *(v[ix] for v in conditions),
                noise_level=rl['noise_level'], clip_range=rl['clip_range'], kl_weight=rl['kl_weight'],
                sample_weights=mask[ix],loss_scale=len(mask[ix])/count, reference_model=reference)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite GRPO loss')
        delta = max(delta, float(stats['log_ratio_abs_max']))
        kl += float(stats['reference_kl'])*len(mask[ix])/batch
        clipped += float(stats['clip_fraction'])*len(mask[ix])/batch
        loss.backward()
        total_loss += loss.detach()
    if (on_policy and delta>1e-3) or (initial and kl>1e-5):
        raise RuntimeError(f'GRPO sampling/replay or SFT mismatch: delta={delta}, KL={kl}')
    norm=torch.nn.utils.clip_grad_norm_(parameters,rl['gradient_clip'],error_if_nonfinite=True)
    optimizer.step()
    return total_loss,float(norm),dict(reference_kl=kl,log_ratio_abs_max=delta,clip_fraction=clipped)


def regression_weights(method, combined, valid, temperature=1.0):
    """Per-candidate regression weights; each valid group sums to 1, rejected groups to 0.

    best_of_n puts all weight on the highest combined reward (first index on ties).
    reward_weighted uses softmax(z / temperature) of the within-group z-scored reward.
    """
    if combined.ndim != 2 or valid.shape != combined.shape[:1]:
        raise ValueError('Expected [prompts, group] rewards and [prompts] validity')
    if method == 'best_of_n':
        weights = torch.zeros_like(combined, dtype=torch.float32)
        weights[torch.arange(len(combined), device=combined.device), combined.argmax(1)] = 1.
    elif method == 'reward_weighted':
        if not temperature > 0:
            raise ValueError('reward_weighted requires a positive temperature')
        z, _ = group_advantages(combined)
        weights = torch.softmax(z / temperature, dim=1)
    else:
        raise ValueError(f'Unknown regression method {method}')
    return weights * valid[:, None].to(weights.dtype)


def regression_update(model, reference, target, conditions, sample_weight, optimizer, parameters, settings,
                      initial):
    """Weighted conditional flow matching on fixed endpoints plus a frozen-SFT velocity anchor.

    loss = sum_i w_i [ ||v_theta(x_t) - (x1_i - eps)||^2 + lambda ||v_theta(x_t) - v_SFT(x_t)||^2 ] / sum_i w_i
    """
    rl, alt = settings['rl'], settings['alternative']
    width = alt['candidate_microbatch']
    reference_weight = float(alt['reference_weight'])
    keep = sample_weight > 0
    if not bool(keep.any()):
        raise ValueError('Regression update needs at least one positive weight')
    target, sample_weight = target[keep], sample_weight[keep].float()
    observed, enroll, lengths, elengths = (v[keep].to(target.device) for v in conditions)
    state, time_points, target_velocity = draw_training_inputs(target)
    total_weight = float(sample_weight.sum())
    optimizer.zero_grad(set_to_none=True)
    total_loss = target.new_zeros((), dtype=torch.float32)
    data_sum = anchor_sum = 0.
    for i in range(0, len(target), width):
        ix = slice(i, i + width)
        args = (state[ix], time_points[ix], enroll[ix], observed[ix], lengths[ix], elengths[ix])
        with autocast():
            with torch.no_grad():
                anchor_velocity = reference(*args)
            policy = model(*args)
        data = masked_mean((policy.float() - target_velocity[ix].float()).square(), lengths[ix])
        anchor = masked_mean((policy.float() - anchor_velocity.float()).square(), lengths[ix])
        w = sample_weight[ix]
        loss = ((data + reference_weight * anchor) * w).sum() / total_weight
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite regression loss')
        loss.backward()
        total_loss += loss.detach()
        data_sum += float((data.detach() * w).sum())
        anchor_sum += float((anchor.detach() * w).sum())
    anchor_mean = anchor_sum / total_weight
    if initial and anchor_mean > 1e-8:
        raise RuntimeError(f'Initial policy and frozen SFT differ: anchor={anchor_mean}')
    norm = torch.nn.utils.clip_grad_norm_(parameters, rl['gradient_clip'], error_if_nonfinite=True)
    optimizer.step()
    return total_loss, float(norm), dict(data_mse=data_sum / total_weight, anchor_mse=anchor_mean,
                                         regression_items=int(len(target)),
                                         weight_max=float(sample_weight.max()))


def train_online(system, reference, dataset, settings, optimizer, parameters, scales, weights, progress,
                 reward_client, finish_step):
    alt,rl = settings['alternative'],settings['rl']
    if (reference is None or any(p.requires_grad for p in reference.parameters())
            or {p.data_ptr() for p in parameters} & {p.data_ptr() for p in reference.parameters()}):
        raise ValueError('Online full-parameter RL requires an independent frozen teacher')
    method = alt['method']
    totals = progress.setdefault('rollout_diagnostics', {})
    consecutive_empty = 0
    while progress['updates'] < rl['max_updates']:
        target,cond,transitions,raw,finite,valid,scores,adv = draw(system,dataset,reward_client(),settings,
            settings['seed']+1000+progress['rollouts'],scales,weights)
        record_dispersion(totals,raw,finite,valid,scores,adv,scales)
        progress['rollouts'] += 1
        progress['prompts_seen'] += len(valid)
        progress['valid_prompts_seen'] += int(valid.sum())
        if not valid.any():
            consecutive_empty += 1
            if consecutive_empty >= 100:
                raise RuntimeError('100 consecutive unusable rollouts')
            continue
        consecutive_empty = 0
        keep = valid.repeat_interleave(rl['group_size'])
        extra = dict(reward_means=raw[keep].mean(0).tolist())
        if method == 'flow_dpo_online':
            pairs = select_pairs(target[keep],tuple(v[keep] for v in cond),scores[valid],{},
                                 alt.get('pairs_per_group', 1))
            paired = pairs['target'].to(target.device)
            extra['mean_pair_reward_gap'] = sum(pairs['reward_gap']) / len(pairs['reward_gap'])
        elif method in ('best_of_n', 'reward_weighted'):
            candidate_weight = regression_weights(method, scores, valid,
                                                  alt.get('temperature', 1.0)).flatten()
            # Selected-candidate reward minus group mean, in combined-reward units (diagnostic only).
            chosen = (regression_weights(method, scores, valid, alt.get('temperature', 1.0)) * scores).sum(1)
            extra['mean_selected_gain'] = float((chosen - scores.mean(1))[valid].mean())
        for replay in range(rl['updates_per_rollout']):
            if method=='grpo':
                loss,norm,stats = grpo_update(system.model,reference,cond,transitions,adv,valid,optimizer,
                    parameters,settings,on_policy=replay==0,initial=progress['updates']==0)
                extra.update(stats)
            elif method in ('best_of_n', 'reward_weighted'):
                loss,norm,stats = regression_update(system.model,reference,target,cond,candidate_weight,
                    optimizer,parameters,settings,initial=progress['updates']==0)
                extra.update(stats)
            else:
                loss,logits,norm = flow_dpo_update(system.model,paired,pairs['conditions'],alt['beta'],
                    optimizer,parameters,rl['gradient_clip'],check_initial=progress['updates']==0,
                    reference_model=reference)
                extra['mean_logit'] = float(logits.mean())
            progress['updates'] += 1
        finish_step(loss,norm,extra)
