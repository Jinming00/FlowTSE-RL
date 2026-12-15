#!/usr/bin/env python3
"""Shared-noise RLOO, PPO-Clip and A2C+GAE for FlowTSE-RL."""
import argparse
from contextlib import nullcontext
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flowtse_rl.config import load_config
from flowtse_rl.data import PrecomputedLibriMixDataset, collate_mixtures
from flowtse_rl.engine import FlowSystem
from flowtse_rl.inference import extract_chunked
from flowtse_rl.rl import (
    Transition,
    inject_lora,
    lengths_to_mask,
    masked_mean,
    reference_policy,
    sde_stats,
    transition_log_density,
)
from v2_rl.critic import TemporalValueCritic
from v2_rl.rewards import CompositeRewardScorer

BASE_CKPT = ROOT / "checkpoints" / "baseline-epoch0460-step465060.ckpt"
stop_requested = False


def request_stop(*_):
    global stop_requested
    stop_requested = True


def write_atomic(path: Path, writer):
    tmp = path.with_name("." + path.name + ".partial")
    with tmp.open("wb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode() + b"\n"
    write_atomic(path, lambda f: f.write(data))


def bf16():
    return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)


def data_for(cfg, split: str, seed: int = 42):
    dc = dict(cfg["data"], seed=seed)
    if split == "train":
        dirs = dc["train_dirs"]
    else:
        dirs = [dc["validation_dir" if split == "dev" else "test_dir"]]
        dc["segment_seconds"] = None
    return PrecomputedLibriMixDataset(dirs, dc["metadata_dir"], cfg["audio"], dc, split == "train")


@torch.no_grad()
def sample_window_sde_shared_init(
    model,
    mixture,
    enrollment,
    mixture_lengths,
    enrollment_lengths,
    group: int,
    steps: int = 4,
    start_step: int = 1,
    window_size: int = 2,
    noise_level: float = 0.4,
    generator=None,
):
    """Windowed SDE rollout sharing initial Gaussian x_0 across the G candidates of each prompt."""
    if not 1 <= start_step or window_size < 1 or start_step + window_size > steps:
        raise ValueError("SDE window must avoid step zero and fit inside time grid")
    bsz = mixture.shape[0]
    assert bsz % group == 0
    prompts = bsz // group
    init_noise = torch.randn(
        (prompts, mixture.shape[1], mixture.shape[2]),
        device=mixture.device,
        dtype=torch.float32,
        generator=generator,
    )
    state = init_noise.repeat_interleave(group, dim=0)
    mask = lengths_to_mask(mixture_lengths, mixture.shape[-1])[:, None]
    state = state.masked_fill(~mask, 0.0)
    records = []
    dt = 1.0 / steps
    for index in range(steps):
        t = torch.full((bsz,), index / steps, device=state.device, dtype=torch.float32)
        vel = model(state, t, enrollment, mixture, mixture_lengths, enrollment_lengths).float()
        if start_step <= index < start_step + window_size:
            mean, std = sde_stats(state, vel, t, dt, noise_level)
            z = torch.randn(state.shape, device=state.device, dtype=torch.float32, generator=generator)
            action = (mean + std * z).masked_fill(~mask, 0.0)
            logp = transition_log_density(action, mean, std, mixture_lengths)
            records.append(Transition(state=state, action=action, time=t, dt=dt, old_log_density=logp))
            state = action
        else:
            state = (state + vel * dt).masked_fill(~mask, 0.0)
    return state, records


@torch.no_grad()
def precompute_ref_targets(model, records, mix, enroll, lengths, elengths, noise_level: float):
    """Compute frozen SFT ref_mean and 1-step denoised x1_hat_ref once per rollout."""
    ref_means, x1_hats = [], []
    with reference_policy(model), bf16():
        for rec in records:
            ref_v = model(rec.state, rec.time, enroll, mix, lengths, elengths).float()
            ref_mean, _ = sde_stats(rec.state, ref_v, rec.time, rec.dt, noise_level)
            x1_hat = rec.state.float() + (1.0 - rec.time.float()[:, None, None]) * ref_v
            ref_means.append(ref_mean.detach())
            x1_hats.append(x1_hat.detach())
    return ref_means, x1_hats


def compute_terminal_gae(v_old: torch.Tensor, rewards: torch.Tensor, gamma: float = 1.0, gae_lambda: float = 0.95):
    """Exact terminal-masked GAE in strict FP32.

    Args:
        v_old: [T, B] float32 critic values at each SDE transition.
        rewards: [B] float32 terminal rewards after the final transition.
    Returns:
        advantages: [T, B] float32
        returns: [T, B] float32
        explained_variance: float
    """
    v_old = v_old.float().detach()
    rewards = rewards.float().detach()
    T, B = v_old.shape
    r_step = torch.zeros_like(v_old)
    r_step[-1] = rewards
    # Terminal mask: done=1 at k=T-1 -> V(s_terminal) = 0.0!
    v_next = torch.cat([v_old[1:], torch.zeros((1, B), device=v_old.device, dtype=torch.float32)], dim=0)
    deltas = r_step + gamma * v_next - v_old
    gae = torch.zeros((B,), device=v_old.device, dtype=torch.float32)
    advs = [None] * T
    for k in range(T - 1, -1, -1):
        gae = deltas[k] + gamma * gae_lambda * gae
        advs[k] = gae
    advantages = torch.stack(advs, dim=0)
    returns = advantages + v_old
    var_y = returns.var(unbiased=False)
    ev = float(1.0 - (returns - v_old).var(unbiased=False) / var_y.clamp_min(1e-8)) if var_y > 1e-8 else 0.0
    return advantages, returns, ev


class RLAgent:
    def __init__(self, cfg, base_weights, args):
        torch.manual_seed(args.seed)
        self.algo = args.algo
        self.system = FlowSystem(cfg)
        self.system.load_state_dict(base_weights, strict=True)
        inject_lora(self.system.model, rank=args.lora_rank, alpha=args.lora_alpha)
        self.system.cuda().eval()
        self.params = {k: p for k, p in self.system.model.named_parameters() if p.requires_grad}
        self.policy_optim = torch.optim.AdamW(self.params.values(), lr=args.policy_lr, weight_decay=0.0)

        self.critic = None
        self.value_optim = None
        if args.algo in ("ppo", "a2c"):
            self.critic = TemporalValueCritic(mel_dim=100, hidden=192, time_dim=64, init_bias=0.62).cuda().train()
            self.value_optim = torch.optim.AdamW(self.critic.parameters(), lr=args.value_lr, weight_decay=1e-4)

    def snapshot(self):
        data = {
            "adapter": {k: p.detach().cpu() for k, p in self.params.items()},
            "policy_optimizer": self.policy_optim.state_dict(),
        }
        if self.critic is not None:
            data["critic"] = {k: v.detach().cpu() for k, v in self.critic.state_dict().items()}
            data["value_optimizer"] = self.value_optim.state_dict()
        return data

    def restore(self, snapshot):
        if self.params.keys() != snapshot["adapter"].keys():
            raise ValueError("Adapter parameter mismatch")
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(snapshot["adapter"][k].to(p.device))
        self.policy_optim.load_state_dict(snapshot["policy_optimizer"])
        if self.critic is not None and "critic" in snapshot:
            self.critic.load_state_dict(snapshot["critic"])
            self.value_optim.load_state_dict(snapshot["value_optimizer"])


@torch.no_grad()
def prepare_inputs(system, items, group: int):
    batch = collate_mixtures(items)
    mix, lengths = system.frontend(batch["mixture"].cuda(), batch["mixture_lengths"].cuda())
    enroll, elengths = system.frontend(batch["enrollment"].cuda(), batch["enrollment_lengths"].cuda())
    return tuple(x.repeat_interleave(group, dim=0) for x in (mix, enroll, lengths, elengths))


def rollout_batch(agent: RLAgent, items, step_idx: int, scorer: CompositeRewardScorer, args):
    """Roll out micro-batches, score composite rewards, and cache ref targets."""
    micro_bundles = []
    prompts_total = len(items)
    micro = min(args.micro_prompts, prompts_total)
    for offset in range(0, prompts_total, micro):
        chunk = items[offset : offset + micro]
        inputs = prepare_inputs(agent.system, chunk, args.group)
        mix, enroll, lengths, elengths = inputs
        gen = torch.Generator(device="cuda").manual_seed(300000 + step_idx * 100 + offset)
        with bf16(), torch.no_grad():
            mel, records = sample_window_sde_shared_init(
                agent.system.model,
                mix,
                enroll,
                lengths,
                elengths,
                group=args.group,
                steps=args.steps,
                start_step=args.sde_start,
                window_size=args.sde_window,
                noise_level=args.noise_level,
                generator=gen,
            )
            refs = [it["target"] for it in chunk for _ in range(args.group)]
            enrolls = [it["enrollment"] for it in chunk]
            sizes = torch.tensor([r.numel() for r in refs], device="cuda", dtype=torch.long)
            waves = agent.system.vocoder(mel, sizes)
        score_dict = scorer.score_batch(waves, refs, enrolls, group=args.group)
        rewards_pg = torch.from_numpy(score_dict["reward"]).to("cuda", dtype=torch.float32)  # [P_m, G]
        if not torch.isfinite(rewards_pg).all():
            raise FloatingPointError("Non-finite composite reward")
        ref_means, x1_hats = precompute_ref_targets(
            agent.system.model, records, mix, enroll, lengths, elengths, args.noise_level
        )
        micro_bundles.append({
            "inputs": inputs,
            "records": records,
            "ref_means": ref_means,
            "x1_hats": x1_hats,
            "rewards_pg": rewards_pg,
            "score_dict": score_dict,
            "weight": len(chunk) / prompts_total,
        })
    return micro_bundles


def step_rloo(agent: RLAgent, bundles, args):
    """Fixed RLOO: exact unbiased per-prompt LOO + batch-level scalar std scaling."""
    # Gather all [P_m, G] rewards across micro-batches to compute a single batch-level std
    all_raw = []
    for b in bundles:
        r = b["rewards_pg"]  # [P_m, G]
        other_mean = (r.sum(dim=1, keepdim=True) - r) / (args.group - 1)
        adv_raw = r - other_mean
        b["adv_raw"] = adv_raw
        all_raw.append(adv_raw.flatten())
    cat_raw = torch.cat(all_raw, dim=0)
    scale = cat_raw.std(correction=0).clamp_min(1e-4)

    agent.policy_optim.zero_grad(set_to_none=True)
    tot_loss, tot_pg, tot_kl = 0.0, 0.0, 0.0
    for b in bundles:
        mix, enroll, lengths, elengths = b["inputs"]
        adv = (b["adv_raw"] / scale).clamp(-5.0, 5.0).flatten()  # [P_m * G]
        w = b["weight"]
        terms, pgs, kls = [], [], []
        with bf16():
            for rec, ref_mean in zip(b["records"], b["ref_means"]):
                vel = agent.system.model(rec.state, rec.time, enroll, mix, lengths, elengths)
                mean, std = sde_stats(rec.state, vel, rec.time, rec.dt, args.noise_level)
                logp = transition_log_density(rec.action, mean, std, lengths)
                kl = masked_mean((mean - ref_mean).square() / (2.0 * std.square()), lengths)
                pg = -(adv * logp).mean()
                kl_m = kl.mean()
                terms.append(pg + args.kl_weight * kl_m)
                pgs.append(pg.detach())
                kls.append(kl_m.detach())
            loss = torch.stack(terms).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite RLOO loss")
        (loss * w).backward()
        tot_loss += w * float(loss.item())
        tot_pg += w * float(torch.stack(pgs).mean().item())
        tot_kl += w * float(torch.stack(kls).mean().item())

    grad_norm = float(clip_grad_norm_(agent.params.values(), 1.0, error_if_nonfinite=True))
    agent.policy_optim.step()
    agent.policy_optim.zero_grad(set_to_none=True)
    return {
        "loss": tot_loss,
        "policy_loss": tot_pg,
        "kl": tot_kl,
        "policy_grad_norm": grad_norm,
        "adv_raw_std": float(scale.item()),
    }


def _compute_critic_gae_bundles(agent: RLAgent, bundles, args):
    """Compute old critic values and prompt-centered terminal-masked FP32 GAE.

    Prompt-centering subtracts the per-prompt mean across the G shared-init trajectories
    at each SDE step k: this cancels prompt-difficulty critic bias identically (zero
    expectation bias in policy gradient) while preserving exact step-wise TD critic credit
    assignment V(s_{p,i,k}) - mean_j V(s_{p,j,k}) across branching SDE states!
    """
    all_advs_per_t = None
    T = len(bundles[0]["records"])
    G = args.group
    evs = []
    with torch.no_grad():
        for b in bundles:
            mix, enroll, lengths, elengths = b["inputs"]
            v_list = []
            for rec, x1_hat in zip(b["records"], b["x1_hats"]):
                v_list.append(agent.critic(rec.state, x1_hat, rec.time, mix, enroll, lengths, elengths))
            v_old = torch.stack(v_list, dim=0)  # [T, P_m*G]
            adv, ret, ev = compute_terminal_gae(
                v_old, b["rewards_pg"].flatten(), gamma=args.gamma, gae_lambda=args.gae_lambda
            )
            # Prompt-center GAE per step k across the G candidates of each prompt
            P_m = adv.shape[1] // G
            adv_pg = adv.reshape(T, P_m, G)
            adv_centered = (adv_pg - adv_pg.mean(dim=2, keepdim=True)).reshape(T, P_m * G)

            b["v_old"] = v_old
            b["adv_raw"] = adv_centered
            b["returns"] = ret
            evs.append(ev)
            if all_advs_per_t is None:
                all_advs_per_t = [[adv_centered[k]] for k in range(T)]
            else:
                for k in range(T):
                    all_advs_per_t[k].append(adv_centered[k])

    # Batch-level per-timestep scalar std normalization (preserves zero-mean per prompt!)
    stds = []
    for k in range(T):
        cat_k = torch.cat(all_advs_per_t[k], dim=0)
        stds.append(cat_k.std(correction=0).clamp_min(1e-4))
    for b in bundles:
        normed = []
        for k in range(T):
            ak = (b["adv_raw"][k] / stds[k]).clamp(-5.0, 5.0)
            normed.append(ak)
        b["adv_norm"] = torch.stack(normed, dim=0)  # [T, B_m]
    return float(np.mean(evs)), float(torch.stack(stds).mean().item())


def _update_critic_only(agent: RLAgent, bundles, args, use_vf_clip: bool):
    """Run lightweight FP32 critic update on cached x1_hat_ref features."""
    agent.value_optim.zero_grad(set_to_none=True)
    tot_vloss = 0.0
    for b in bundles:
        mix, enroll, lengths, elengths = b["inputs"]
        w = b["weight"]
        vlosses = []
        for k, (rec, x1_hat) in enumerate(zip(b["records"], b["x1_hats"])):
            v_pred = agent.critic(rec.state, x1_hat, rec.time, mix, enroll, lengths, elengths)
            target = b["returns"][k]
            if use_vf_clip:
                v_old_k = b["v_old"][k]
                v_clipped = v_old_k + (v_pred - v_old_k).clamp(-args.vf_clip, args.vf_clip)
                l1 = (v_pred - target).square()
                l2 = (v_clipped - target).square()
                vlosses.append(0.5 * torch.maximum(l1, l2).mean())
            else:
                vlosses.append(torch.nn.functional.smooth_l1_loss(v_pred, target, beta=0.1))
        vloss = torch.stack(vlosses).mean()
        (vloss * w).backward()
        tot_vloss += w * float(vloss.item())
    vnorm = float(clip_grad_norm_(agent.critic.parameters(), 2.0, error_if_nonfinite=True))
    agent.value_optim.step()
    agent.value_optim.zero_grad(set_to_none=True)
    return tot_vloss, vnorm


def step_ppo(agent: RLAgent, bundles, step_number: int, args):
    """Fixed PPO-Clip: FP32 TemporalValueCritic + terminal GAE + multi-epoch clipped surrogate."""
    ev, adv_raw_std = _compute_critic_gae_bundles(agent, bundles, args)
    warmup = step_number <= args.critic_warmup

    if warmup:
        vloss, vnorm = 0.0, 0.0
        for _ in range(args.critic_extra_steps + 1):
            vloss, vnorm = _update_critic_only(agent, bundles, args, use_vf_clip=False)
        return {
            "warmup": 1.0,
            "policy_loss": 0.0,
            "value_loss": vloss,
            "kl": 0.0,
            "ratio": 1.0,
            "clip_frac": 0.0,
            "explained_variance": ev,
            "policy_grad_norm": 0.0,
            "value_grad_norm": vnorm,
            "adv_raw_std": adv_raw_std,
        }

    # Multi-epoch PPO-Clip updates (ratio genuinely moves away from 1 on epoch >= 2!)
    last_pg, last_kl, last_ratio, last_clip, last_pnorm = 0.0, 0.0, 1.0, 0.0, 0.0
    last_vloss, last_vnorm = 0.0, 0.0
    for ep in range(args.ppo_epochs):
        agent.policy_optim.zero_grad(set_to_none=True)
        tot_pg, tot_kl, tot_ratio, tot_clip = 0.0, 0.0, 0.0, 0.0
        for b in bundles:
            mix, enroll, lengths, elengths = b["inputs"]
            w = b["weight"]
            terms, pgs, kls, ratios, clips = [], [], [], [], []
            with bf16():
                for k, (rec, ref_mean) in enumerate(zip(b["records"], b["ref_means"])):
                    vel = agent.system.model(rec.state, rec.time, enroll, mix, lengths, elengths)
                    mean, std = sde_stats(rec.state, vel, rec.time, rec.dt, args.noise_level)
                    new_logp = transition_log_density(rec.action, mean, std, lengths)
                    ratio = (new_logp - rec.old_log_density).clamp(-20.0, 20.0).exp()
                    adv_k = b["adv_norm"][k]
                    surr1 = ratio * adv_k
                    surr2 = ratio.clamp(1.0 - args.clip_range, 1.0 + args.clip_range) * adv_k
                    pg = -torch.minimum(surr1, surr2).mean()
                    kl = masked_mean((mean - ref_mean).square() / (2.0 * std.square()), lengths).mean()
                    terms.append(pg + args.kl_weight * kl)
                    pgs.append(pg.detach())
                    kls.append(kl.detach())
                    ratios.append(ratio.detach().mean())
                    clips.append(((ratio.detach() - 1.0).abs() > args.clip_range).float().mean())
                loss = torch.stack(terms).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO policy loss")
            (loss * w).backward()
            tot_pg += w * float(torch.stack(pgs).mean().item())
            tot_kl += w * float(torch.stack(kls).mean().item())
            tot_ratio += w * float(torch.stack(ratios).mean().item())
            tot_clip += w * float(torch.stack(clips).mean().item())
        last_pnorm = float(clip_grad_norm_(agent.params.values(), 1.0, error_if_nonfinite=True))
        agent.policy_optim.step()
        agent.policy_optim.zero_grad(set_to_none=True)
        last_pg, last_kl, last_ratio, last_clip = tot_pg, tot_kl, tot_ratio, tot_clip
        last_vloss, last_vnorm = _update_critic_only(agent, bundles, args, use_vf_clip=True)

    for _ in range(args.critic_extra_steps):
        last_vloss, last_vnorm = _update_critic_only(agent, bundles, args, use_vf_clip=True)

    return {
        "warmup": 0.0,
        "policy_loss": last_pg,
        "value_loss": last_vloss,
        "kl": last_kl,
        "ratio": last_ratio,
        "clip_frac": last_clip,
        "explained_variance": ev,
        "policy_grad_norm": last_pnorm,
        "value_grad_norm": last_vnorm,
        "adv_raw_std": adv_raw_std,
    }


def step_a2c(agent: RLAgent, bundles, step_number: int, args):
    """Fixed A2C+GAE: terminal-masked FP32 GAE + single on-policy actor update (no PPO clip)."""
    ev, adv_raw_std = _compute_critic_gae_bundles(agent, bundles, args)
    warmup = step_number <= args.critic_warmup

    if warmup:
        vloss, vnorm = 0.0, 0.0
        for _ in range(args.critic_extra_steps + 1):
            vloss, vnorm = _update_critic_only(agent, bundles, args, use_vf_clip=False)
        return {
            "warmup": 1.0,
            "policy_loss": 0.0,
            "value_loss": vloss,
            "kl": 0.0,
            "explained_variance": ev,
            "policy_grad_norm": 0.0,
            "value_grad_norm": vnorm,
            "adv_raw_std": adv_raw_std,
        }

    # Single on-policy A2C actor update
    agent.policy_optim.zero_grad(set_to_none=True)
    tot_pg, tot_kl = 0.0, 0.0
    for b in bundles:
        mix, enroll, lengths, elengths = b["inputs"]
        w = b["weight"]
        terms, pgs, kls = [], [], []
        with bf16():
            for k, (rec, ref_mean) in enumerate(zip(b["records"], b["ref_means"])):
                vel = agent.system.model(rec.state, rec.time, enroll, mix, lengths, elengths)
                mean, std = sde_stats(rec.state, vel, rec.time, rec.dt, args.noise_level)
                logp = transition_log_density(rec.action, mean, std, lengths)
                adv_k = b["adv_norm"][k]
                pg = -(adv_k * logp).mean()
                kl = masked_mean((mean - ref_mean).square() / (2.0 * std.square()), lengths).mean()
                terms.append(pg + args.kl_weight * kl)
                pgs.append(pg.detach())
                kls.append(kl.detach())
            loss = torch.stack(terms).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite A2C policy loss")
        (loss * w).backward()
        tot_pg += w * float(torch.stack(pgs).mean().item())
        tot_kl += w * float(torch.stack(kls).mean().item())
    pnorm = float(clip_grad_norm_(agent.params.values(), 1.0, error_if_nonfinite=True))
    agent.policy_optim.step()
    agent.policy_optim.zero_grad(set_to_none=True)

    # Update FP32 critic (1 + extra lightweight steps)
    vloss, vnorm = 0.0, 0.0
    for _ in range(args.critic_extra_steps + 1):
        vloss, vnorm = _update_critic_only(agent, bundles, args, use_vf_clip=False)

    return {
        "warmup": 0.0,
        "policy_loss": tot_pg,
        "value_loss": vloss,
        "kl": tot_kl,
        "explained_variance": ev,
        "policy_grad_norm": pnorm,
        "value_grad_norm": vnorm,
        "adv_raw_std": adv_raw_std,
    }


@torch.inference_mode()
def evaluate_dev(agent: RLAgent, devset, scorer: CompositeRewardScorer, limit: int, seed: int, steps: int):
    """Fast matched DEV evaluation comparing current policy vs frozen SFT baseline on all 5 fast metrics."""
    order = np.random.default_rng(731).permutation(len(devset))[:limit].tolist()
    sft_preds, pol_preds, refs, enrolls = [], [], [], []
    for idx in order:
        item = devset[idx]
        with reference_policy(agent.system.model), bf16():
            w_sft = extract_chunked(agent.system, item["mixture"], item["enrollment"], seed=seed + idx, steps=steps)
        with bf16():
            w_pol = extract_chunked(agent.system, item["mixture"], item["enrollment"], seed=seed + idx, steps=steps)
        sft_preds.append(w_sft.cpu())
        pol_preds.append(w_pol.cpu())
        refs.append(item["target"])
        enrolls.append(item["enrollment"])

    # Score in batches of 16 using CompositeRewardScorer (group=1)
    def score_all(preds):
        agg = {k: [] for k in ("reward", "estoi", "pesq", "sim_enroll", "ovrl", "p808", "asr_acc", "wer_proxy")}
        for s in range(0, len(preds), 16):
            res = scorer.score_batch(preds[s : s + 16], refs[s : s + 16], enrolls[s : s + 16], group=1)
            for k in agg:
                agg[k].extend(res[k].flatten().tolist())
        return {k: float(np.mean(v)) for k, v in agg.items()}

    sft_m = score_all(sft_preds)
    pol_m = score_all(pol_preds)
    delta = {k: pol_m[k] - sft_m[k] for k in sft_m}
    return {"pairs": len(order), "sft": sft_m, "policy": pol_m, "delta": delta}


def save_ckpt(run_dir: Path, agent: RLAgent, step: int, recipe: dict, name: str = None):
    ck_dir = run_dir / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    fname = name or f"step-{step:08d}.pt"
    path = ck_dir / fname
    payload = {
        "step": step,
        "recipe": recipe,
        "agent": agent.snapshot(),
        "torch_cpu": torch.get_rng_state(),
        "torch_gpu": torch.cuda.get_rng_state(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }
    write_atomic(path, lambda f: torch.save(payload, f))
    if name is None:
        # Keep milestones (every 500) and latest 2 regular checkpoints
        regulars = sorted(ck_dir.glob("step-????????.pt"))
        for old in regulars[:-2]:
            num = int(old.stem.split("-")[1])
            if num % 500 != 0:
                old.unlink(missing_ok=True)
        write_json(run_dir / "progress.json", {"step": step, "target": recipe["budget"], "checkpoint": fname})
    print(f"CHECKPOINT {step} {fname}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=("rloo", "ppo", "a2c"), required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--micro-prompts", type=int, default=4)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--sde-start", type=int, default=1)
    parser.add_argument("--sde-window", type=int, default=2)
    parser.add_argument("--noise-level", type=float, default=0.4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--policy-lr", type=float, default=2.5e-5)
    parser.add_argument("--value-lr", type=float, default=3e-4)
    parser.add_argument("--kl-weight", type=float, default=0.01)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--vf-clip", type=float, default=0.2)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--critic-warmup", type=int, default=40)
    parser.add_argument("--critic-extra-steps", type=int, default=3)
    parser.add_argument("--w-estoi", type=float, default=0.40)
    parser.add_argument("--w-pesq", type=float, default=0.30)
    parser.add_argument("--w-sim", type=float, default=0.15)
    parser.add_argument("--w-dnsmos", type=float, default=0.15)
    parser.add_argument("--w-asr", type=float, default=0.0)
    parser.add_argument("--dev-every", type=int, default=500)
    parser.add_argument("--dev-limit", type=int, default=96)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_dir = ROOT / "runs_v2" / args.run_name
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    lock = (run_dir / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (run_dir / "complete.json").is_file():
        print("Already complete:", run_dir, flush=True)
        return

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")

    cfg = load_config(ROOT / "configs" / "on_policy.yaml")
    cfg["model"]["compile_blocks"] = False
    cfg["vocoder"]["checkpoint_dir"] = str(ROOT / cfg["vocoder"]["checkpoint_dir"])
    payload = torch.load(BASE_CKPT, map_location="cpu", mmap=True, weights_only=False)
    assert payload["global_step"] == 465060

    agent = RLAgent(cfg, payload["state_dict"], args)
    trainset = data_for(cfg, "train", seed=args.seed)
    devset = data_for(cfg, "dev", seed=args.seed)
    scorer = CompositeRewardScorer(
        ROOT,
        device="cuda",
        workers=args.workers,
        w_estoi=args.w_estoi,
        w_pesq=args.w_pesq,
        w_sim=args.w_sim,
        w_dnsmos=args.w_dnsmos,
        w_asr=args.w_asr,
    )

    recipe = vars(args).copy()
    recipe["base_ckpt"] = BASE_CKPT.name
    recipe["train_pairs"] = len(trainset)
    recipe_path = run_dir / "recipe.json"
    if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError(f"Recipe mismatch in {run_dir}")
    write_json(recipe_path, recipe)
    print(f"RUN {run_dir} GPU={torch.cuda.get_device_name()} algo={args.algo} budget={args.budget}", flush=True)

    # Resume if regular checkpoint exists
    first = 0
    best_delta = -1e9
    best_step = 0
    best_meta = run_dir / "best_dev.json"
    if best_meta.exists():
        bm = json.loads(best_meta.read_text())
        best_delta = float(bm["delta"]["reward"])
        best_step = int(bm["step"])

    regulars = sorted((run_dir / "checkpoints").glob("step-????????.pt"))
    if regulars:
        ck = torch.load(regulars[-1], map_location="cpu", weights_only=False)
        agent.restore(ck["agent"])
        torch.set_rng_state(ck["torch_cpu"])
        torch.cuda.set_rng_state(ck["torch_gpu"])
        np.random.set_state(ck["numpy"])
        random.setstate(ck["python"])
        first = int(ck["step"])
        print(f"RESUMED step={first} best_step={best_step} best_delta={best_delta:+.5f}", flush=True)

    # Build deterministic multi-epoch index order so budget can exceed 1 pass seamlessly
    rng = np.random.default_rng(args.seed)
    n_train = len(trainset)
    if not n_train:
        raise ValueError("Empty on-policy training split")
    need_items = args.budget * args.prompts
    orders = []
    while sum(len(o) for o in orders) < need_items:
        orders.append(rng.permutation(n_train))
    order = np.concatenate(orders)[:need_items]

    log_path = run_dir / "train.jsonl"
    started = time.monotonic()
    with log_path.open("a", buffering=1) as trace:
        for idx in range(first, args.budget):
            step_num = idx + 1
            indices = order[idx * args.prompts : (idx + 1) * args.prompts]
            random.seed(args.seed + idx)
            items = [trainset[int(i)] for i in indices]

            bundles = rollout_batch(agent, items, idx, scorer, args)
            if args.algo == "rloo":
                opt_m = step_rloo(agent, bundles, args)
            elif args.algo == "ppo":
                opt_m = step_ppo(agent, bundles, step_num, args)
            else:
                opt_m = step_a2c(agent, bundles, step_num, args)

            # Aggregate reward component diagnostics across micro-batches
            rew_m = {}
            for k in ("reward", "estoi", "pesq", "sim_enroll", "ovrl", "p808", "asr_acc", "wer_proxy"):
                vals = np.concatenate([b["score_dict"][k].flatten() for b in bundles])
                rew_m[k] = float(vals.mean())
            rew_m["within_group_std"] = float(
                np.mean([b["score_dict"]["reward"].std(axis=1).mean() for b in bundles])
            )

            row = {"step": step_num, "algo": args.algo, **rew_m, **opt_m}
            trace.write(json.dumps(row, allow_nan=False) + "\n")

            if step_num <= 5 or step_num % 25 == 0 or step_num == args.budget:
                sec_per = (time.monotonic() - started) / max(step_num - first, 1)
                ev_str = f" ev={opt_m['explained_variance']:.3f}" if "explained_variance" in opt_m else ""
                cf_str = f" clip={opt_m['clip_frac']:.3f}" if "clip_frac" in opt_m else ""
                vl_str = f" vloss={opt_m['value_loss']:.5f}" if "value_loss" in opt_m else ""
                asr_str = f" asr={rew_m['asr_acc']:.4f} wer={rew_m['wer_proxy']*100:.1f}%" if args.w_asr > 0 else ""
                print(
                    f"[{args.algo} step {step_num}/{args.budget}] "
                    f"R={rew_m['reward']:.4f} estoi={rew_m['estoi']:.4f} pesq={rew_m['pesq']:.3f} "
                    f"sim={rew_m['sim_enroll']:.4f} ovrl={rew_m['ovrl']:.3f} p808={rew_m['p808']:.3f}{asr_str} "
                    f"kl={opt_m['kl']:.5f} pgn={opt_m['policy_grad_norm']:.4f}{vl_str}{ev_str}{cf_str} "
                    f"({sec_per:.2f}s/step)",
                    flush=True,
                )

            ending = (step_num == args.budget) or stop_requested
            if step_num % args.save_every == 0 or ending:
                trace.flush()
                save_ckpt(run_dir, agent, step_num, recipe)

            if (args.dev_every > 0 and step_num % args.dev_every == 0) or step_num == args.budget:
                dev_res = evaluate_dev(agent, devset, scorer, args.dev_limit, args.seed, args.steps)
                dev_res["step"] = step_num
                write_json(run_dir / f"dev-step-{step_num:05d}.json", dev_res)
                d = dev_res["delta"]
                print(
                    f"[DEV {args.algo} step {step_num}] "
                    f"dR={d['reward']:+.5f} dESTOI={d['estoi']:+.5f} dPESQ={d['pesq']:+.4f} "
                    f"dOVRL={d['ovrl']:+.4f} dP808={d['p808']:+.4f} dSIM={d['sim_enroll']:+.5f}" + (f" dWER={d['wer_proxy']*100:+.2f}%" if args.w_asr > 0 else "") + " "
                    f"(pol: pesq={dev_res['policy']['pesq']:.4f} estoi={dev_res['policy']['estoi']:.4f} "
                    f"ovrl={dev_res['policy']['ovrl']:.4f} p808={dev_res['policy']['p808']:.4f} "
                    f"sim={dev_res['policy']['sim_enroll']:.4f})",
                    flush=True,
                )
                if d["reward"] > best_delta:
                    best_delta = d["reward"]
                    best_step = step_num
                    write_json(best_meta, dev_res)
                    save_ckpt(run_dir, agent, step_num, recipe, name="best.pt")

            if ending:
                break

    scorer.close()
    if not stop_requested:
        write_json(
            run_dir / "complete.json",
            {"status": "complete", "algo": args.algo, "step": args.budget, "best_step": best_step, "best_delta": best_delta},
        )
        print(f"DONE {run_dir}: best_step={best_step} best_delta={best_delta:+.5f}", flush=True)


if __name__ == "__main__":
    main()
