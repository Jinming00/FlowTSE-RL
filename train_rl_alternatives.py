"""Shared rollout collection and velocity-space policy updates."""
import torch

from flowtse_rl.engine import seed_process
from flowtse_rl.flow import sample_ode
from flowtse_rl.rl import reference_policy, sample_window_sde
from flowtse_rl.rl_preference import advantageflow_loss, flow_dpo_loss, preference_advantages
from flowtse_rl.rl_training import (combine_rewards, decode, group_batch, inputs, preserve_rng,
                                    reward_names, reward_references, waves)


def autocast():
    return torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False)


@torch.no_grad()
def collect_scores(system, policy, dataset, client, settings, seed, vocoder_batch_size, *, return_transitions=False):
    rl = settings['rl']
    with preserve_rng():
        seed_process(seed)
        _, grouped, indices = group_batch(dataset, rl['prompts_per_batch'], rl['group_size'], system.device)
        conditions = inputs(system, grouped)
        with autocast():
            if rl.get('shared_initial_noise') and 'window_size' not in rl:
                raise ValueError('Shared initial noise needs an SDE window')
            if 'window_size' in rl:
                generated, transitions = sample_window_sde(policy, *conditions, steps=rl['steps'],
                    start_step=rl['start_step'], window_size=rl['window_size'], noise_level=rl['noise_level'],
                    shared_noise_group=rl['group_size'] if rl.get('shared_initial_noise') else None)
            else:
                transitions = []
                generated = sample_ode(policy, *conditions, steps=rl['steps'])
    rows = client.score(decode(system, generated, grouped['mixture_lengths'], vocoder_batch_size),
                        waves(grouped, 'target'), waves(grouped, 'enrollment'),
                        system.config['audio']['sample_rate'], **reward_references(grouped))
    if return_transitions:
        return generated, conditions, rows, indices, transitions
    return generated, conditions, rows, indices


@torch.no_grad()
def collect(system, policy, dataset, client, settings, seed, scales, weights, vocoder_batch_size=1, *, allow_empty=False, diagnostic_totals=None):
    generated, conditions, rows, indices = collect_scores(system, policy, dataset, client, settings,
                                                       seed, vocoder_batch_size)
    return select_valid_groups(generated, conditions, rows, settings, scales, weights, indices, seed,
                               allow_empty=allow_empty, diagnostic_totals=diagnostic_totals)


def select_valid_groups(generated, conditions, rows, settings, scales, weights, indices, seed, *, allow_empty=False, diagnostic_totals=None):
    prompts, group_size = settings['rl']['prompts_per_batch'], settings['rl']['group_size']
    names = reward_names(settings['reward'])
    raw = torch.tensor([[row.get(n) if row.get(n) is not None else float('nan') for n in names]
                        for row in rows], device=generated.device)
    finite = torch.isfinite(raw).all(dim=1).reshape(prompts, group_size).all(dim=1)
    combined = combine_rewards(raw.nan_to_num(), scales, weights).reshape(prompts, group_size)
    valid = finite & ((combined.amax(dim=1) - combined.amin(dim=1)) > 1e-6)
    if not bool(valid.any()) and not allow_empty:
        raise RuntimeError(f'No valid candidate group for TRAIN records {indices}')
    if diagnostic_totals is not None:
        from flowtse_rl.rl_online import record_dispersion
        advantages = torch.zeros_like(combined)
        if bool(valid.any()):
            advantages[valid] = preference_advantages(combined[valid],
                settings['alternative']['margin'])[0].reshape(-1, group_size)
        record_dispersion(diagnostic_totals, raw, finite, valid, combined, advantages, scales)
        diagnostic_totals['clipped_advantages'] = diagnostic_totals.get('clipped_advantages', 0) + int(
            (advantages[valid].abs() >= 1).sum())
    keep = valid.repeat_interleave(group_size)
    report = dict(indices=indices, rollout_seed=seed, scored=len(rows), valid_groups=int(valid.sum()),
                  combined_rewards=combined[valid].tolist(), raw_reward_means=raw[keep].mean(0).tolist() if bool(valid.any()) else [])
    return generated[keep], tuple(x[keep] for x in conditions), combined[valid], report


def draw_training_inputs(target, share_pair_noise=False):
    size = len(target) // 2 if share_pair_noise else len(target)
    noise = torch.randn((size, *target.shape[1:]), device=target.device)
    time = torch.rand(size, device=target.device)
    if share_pair_noise:
        noise = noise.repeat_interleave(2, dim=0)
        time = time.repeat_interleave(2)
    weight = time[:, None, None]
    return (1 - weight) * noise + weight * target, time, target - noise


def checked_update(loss, optimizer, parameters, limit):
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('Non-finite training loss')
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, limit, error_if_nonfinite=True)
    optimizer.step()
    return float(norm)


def advantageflow_update(model, rollout_model, target, conditions, advantage, rollout_weight,
                         reference_weight, optimizer, parameters, gradient_limit, *,
                         policy_model=None, sample_weights=None, loss_scale=1.0, align=None,
                         reference_model=None, candidate_microbatch=None):
    state, time_points, target_velocity = draw_training_inputs(target)
    model_args = (state, time_points, conditions[1], conditions[0], *conditions[2:])
    if candidate_microbatch and (align is not None or torch.distributed.is_initialized()):
        raise ValueError("Candidate microbatching supports single-GPU AF")
    width = candidate_microbatch or len(target)
    if candidate_microbatch:
        optimizer.zero_grad(set_to_none=True)
    total_loss = target.new_zeros(())
    for offset in range(0, len(target), width):
        ix = slice(offset, offset + width)
        args = tuple(x[ix] for x in model_args)
        with autocast():
            with torch.no_grad():
                old = rollout_model(*args)
                if reference_model is None:
                    with reference_policy(model):
                        reference = model(*args)
                else:
                    reference = reference_model(*args)
            policy = (model if policy_model is None else policy_model)(*args)
        if align is not None:
            advantage, rollout_weight = align(policy, target_velocity, time_points, conditions[2])
        loss = advantageflow_loss(policy, old, reference, target_velocity[ix], time_points[ix],
            conditions[2][ix], advantage[ix], rollout_weight[ix], reference_weight,
            sample_weights=sample_weights[ix] if sample_weights is not None else None,
            loss_scale=loss_scale)
        if candidate_microbatch:
            weighted = loss * (len(policy) / len(target))
            if not bool(torch.isfinite(weighted)):
                raise RuntimeError("Non-finite AF loss")
            weighted.backward()
            total_loss += weighted.detach()
    if candidate_microbatch:
        norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_limit, error_if_nonfinite=True)
        optimizer.step()
        return total_loss, float(norm)
    if torch.distributed.is_initialized():
        finite = torch.isfinite(loss).to(torch.int32)
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not bool(finite):
            raise RuntimeError('Non-finite AdvantageFlow loss on at least one rank')
    norm = checked_update(loss, optimizer, parameters, gradient_limit)
    return loss.detach(), norm


def select_pairs(target, conditions, rewards, report, pairs_per_group=1):
    """Interleaved (winner, loser) rows; pair k of a group is its k-th best against its k-th worst."""
    starts = torch.arange(len(rewards), device=target.device) * rewards.shape[1]
    if pairs_per_group == 1:
        ids = (starts[:, None] + torch.stack((rewards.argmax(1), rewards.argmin(1)), dim=1)).flatten()
        gap = rewards.amax(1) - rewards.amin(1)
    else:
        if not 1 < pairs_per_group <= rewards.shape[1] // 2:
            raise ValueError('pairs_per_group must keep winners and losers disjoint')
        order = torch.sort(rewards, dim=1, descending=True, stable=True).indices
        win, lose = order[:, :pairs_per_group], order[:, -pairs_per_group:].flip(1)
        ids = (starts[:, None, None] + torch.stack((win, lose), dim=2)).flatten()
        gap = (rewards.gather(1, win) - rewards.gather(1, lose)).flatten()
    return dict(target=target[ids].cpu(), conditions=tuple(x[ids].cpu() for x in conditions),
                reward_gap=gap.tolist(), rollout=report)


def flow_dpo_update(model, target, conditions, beta, optimizer, parameters, gradient_limit,
                    check_initial=False, reference_model=None):
    device = target.device
    observed, enroll, lengths, elengths = (x.to(device) for x in conditions)
    state, time_points, target_velocity = draw_training_inputs(target, share_pair_noise=True)
    model_args = (state, time_points, enroll, observed, lengths, elengths)
    with autocast():
        ref = model if reference_model is None else reference_model
        with torch.no_grad(), reference_policy(ref):
            reference = ref(*model_args)
        policy = model(*model_args)
    loss, logits = flow_dpo_loss(policy, reference, target_velocity, lengths, beta)
    if check_initial and float(logits.abs().max()) > 1e-5:
        raise RuntimeError('Initial policy and DPO reference differ')
    norm = checked_update(loss, optimizer, parameters, gradient_limit)
    return loss.detach(), logits, norm
