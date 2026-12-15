"""TRAIN-only calibration for the speaker-contrast reward.

speaker_contrast = cos(output, clean target) - cos(output, clean interferer).
The scale is the population std over SFT (zero-LoRA) ODE candidates, matching
how the other fixed reward scales were frozen. Existing component scales are
copied unchanged from the base record so only the new channel is new.
"""
from collections import defaultdict
import json
import math
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

from .engine import seed_process
from .flow import sample_ode
from .rl import reference_policy
from .rl_training import (RewardClient, decode, group_batch, inputs, preserve_rng, reward_names,
                          reward_references, waves, write_json)

SEED_OFFSET = 70000


def summarize(rows, group_size):
    valid = [r for r in rows if r.get('speaker_contrast') is not None
             and math.isfinite(r['speaker_contrast'])]
    if len(valid) < 2:
        raise RuntimeError('Too few valid speaker-contrast calibration candidates')
    values = torch.tensor([r['speaker_contrast'] for r in valid], dtype=torch.float64)
    groups = defaultdict(list)
    for r in valid:
        groups[(r['batch'], r['slot'])].append(r['speaker_contrast'])
    complete = [torch.tensor(v, dtype=torch.float64) for v in groups.values() if len(v) == group_size]
    return dict(
        std=float(values.std(correction=0)), mean=float(values.mean()),
        candidates=len(rows), valid=len(valid),
        confused_fraction=float((values < 0).double().mean()),
        mean_target_similarity=sum(r['target_similarity'] for r in valid) / len(valid),
        mean_interferer_similarity=sum(r['interferer_similarity'] for r in valid) / len(valid),
        complete_groups=len(complete),
        within_group_std=float(torch.stack([g.std(correction=0) for g in complete]).mean()) if complete else None,
        mixed_sign_group_fraction=(sum(bool((g.min() < 0) & (g.max() > 0)) for g in complete) / len(complete)
                                   if complete else None),
        all_confused_group_fraction=(sum(bool(g.max() < 0) for g in complete) / len(complete)
                                     if complete else None))


def calibrate(system, dataset, settings, base_path, output_path, batches, *, probe=None):
    rl, reward = settings['rl'], settings['reward']
    names = reward_names(reward)
    if names[-1] != 'speaker_contrast':
        raise ValueError('Speaker-contrast calibration needs reward.speaker_contrast')
    base = json.loads(Path(base_path).read_text())
    if tuple(base['names']) != names[:-1]:
        raise ValueError('Base reward calibration must cover every other reward component')
    if output_path.exists():
        raise FileExistsError(output_path)
    if type(batches) is not int or batches < 1:
        raise ValueError('Calibration batches must be a positive integer')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prompts, group_size = rl['prompts_per_batch'], rl['group_size']
    vocoder_batch = settings.get('alternative', {}).get('vocoder_batch', 1)
    rows = []
    client = RewardClient(reward, output_path.parent)
    try:
        with TemporaryDirectory(prefix='flowtse-calibration-') as ipc:
            client.arrays = Path(ipc) / 'reward_input.npz'
            with preserve_rng(), torch.no_grad(), reference_policy(system.model):
                for batch in range(batches):
                    seed_process(settings['seed'] + SEED_OFFSET + batch)
                    _, grouped, indices = group_batch(dataset, prompts, group_size, system.device)
                    if probe is not None:
                        probe.prepare(batch, indices, grouped)
                    conditions = inputs(system, grouped)
                    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                        generated = sample_ode(system.model, *conditions, steps=rl['steps'])
                    predictions = decode(system, generated, grouped['mixture_lengths'], vocoder_batch)
                    scored = client.score(predictions,
                                          waves(grouped, 'target'), waves(grouped, 'enrollment'),
                                          system.config['audio']['sample_rate'], **reward_references(grouped))
                    extra = (probe.measure(client, grouped, predictions, scored) if probe is not None
                             else [{} for _ in scored])
                    if len(extra) != len(scored):
                        raise ValueError('Calibration probe returned the wrong number of candidates')
                    for position, row in enumerate(scored):
                        rows.append(dict(batch=batch, slot=position // group_size,
                                         record_index=indices[position // group_size], **extra[position],
                                         **{key: row.get(key) for key in ('speaker_contrast', 'target_similarity',
                                                                          'interferer_similarity', 'error')}))
                    print(f'Speaker-contrast calibration {batch + 1}/{batches}', flush=True)
    finally:
        client.close()
    summary = summarize(rows, group_size)
    minimum = float(reward['minimum_scales'][-1])
    scale = max(summary['std'], minimum)
    record = dict(names=list(names), scales=[*base['scales'], scale], count=summary['valid'],
                  base_scales=str(base_path), base_count=base.get('count'),
                  speaker_contrast=dict(summary, minimum_scale=minimum, batches=batches,
                                        sampler='SFT zero-LoRA ODE', steps=rl['steps'],
                                        seed_offset=SEED_OFFSET),
                  rows=rows)
    write_json(output_path, record)
    print(f"Speaker-contrast scale {scale:.6f} | mean {summary['mean']:.4f} | "
          f"confused {summary['confused_fraction']:.3f} | mixed-sign groups {summary['mixed_sign_group_fraction']}",
          flush=True)
    return record
