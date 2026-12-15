"""Freeze population standard deviations from zero-SFT TRAIN candidate rewards."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from .rl import reference_policy
from .rl_training import RewardClient, preserve_rng, reward_names, write_json


def estimate_scales(system, dataset, settings, dest):
    from train_rl_alternatives import collect_scores
    names = reward_names(settings['reward'])
    alt, rl = settings['alternative'], settings['rl']
    rows, indices = [], []
    with TemporaryDirectory() as tmp, preserve_rng(), torch.no_grad(), reference_policy(system.model):
        client = RewardClient(settings['reward'], Path(tmp))
        try:
            for batch in range(rl['calibration_batches']):
                _, _, scored, ids = collect_scores(system, system.model, dataset, client, settings,
                    settings['seed'] + 70000 + batch, alt['vocoder_batch'])
                rows.extend([[r.get(n) if r.get(n) is not None else float('nan') for n in names] for r in scored])
                indices.extend(ids)
        finally:
            client.close()
    raw = torch.tensor(rows, dtype=torch.float64)
    valid = raw[raw.isfinite().all(dim=1)]
    if len(valid) < 2:
        raise ValueError("Insufficient finite training scores for normalization")
    std = valid.std(dim=0, unbiased=False)
    if not bool((std > 0).all()):
        raise ValueError("Cannot normalize a constant training reward")
    record = dict(names=list(names), scales=std.tolist(), count=len(valid), total=len(rows),
                  train_data=alt['train_data'], checkpoint=settings['checkpoint'],
                  seed=settings['seed'], seed_offset=70000, prompt_indices=indices,
                  group_size=rl['group_size'], steps=rl['steps'], window_size=rl['window_size'],
                  start_step=rl['start_step'], noise_level=rl['noise_level'], convention='population_std')
    write_json(dest, record)
    return record
