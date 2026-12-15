"""Shared data, rollout and reward worker utilities for RL post-training."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import select
import subprocess
import time

import numpy as np
import torch
import yaml

from .config import load_config
from .data import PrecomputedLibriMixDataset, collate_mixtures
from .engine import FlowSystem, move_batch, seed_process
from .flow import sample_ode
from .inference import predict_chunked
from .rl import grpo_loss, group_advantages, inject_lora, reference_policy
from .rl import sample_window_sde


REWARD_NAMES = ("dnsmos_ovrl", "pesq", "enrollment_similarity")


def reward_names(config):
    names = REWARD_NAMES if config.get("enrollment_reward", True) else REWARD_NAMES[:2]
    asr = config.get('asr')
    if asr:
        if asr.get('reference') != 'clean_crop_asr':
            raise ValueError('Training ASR requires explicitly selected clean_crop_asr references')
        names += ('wer_reward',)
    if config.get('speaker_contrast'):
        names += ('speaker_contrast',)
    if config.get("nisqa"):
        names += ("nisqa",)
    if config.get("estoi"):
        names += ("estoi",)
    return names


def reward_references(batch):
    """Extra clean references for optional rewards (speaker contrast)."""
    return dict(interferers=waves(batch, 'interferer')) if 'interferer' in batch else {}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class RewardClient:
    def __init__(self, config, output, device_index=None):
        self.output = Path(output)
        self.arrays = self.output / "reward_input.npz"
        self.log = (self.output / "reward_backend.log").open("a")
        command = [config["python"], "-m", "flowtse_rl.rl_rewards", "--dns-model", config["dns_model"],
                   "--speaker-model", config["speaker_model"], "--device", config["device"],
                   "--workers", str(config["workers"])]
        names = reward_names(config)
        if "speaker_batch_size" in config:
            command += ["--speaker-batch-size", str(config["speaker_batch_size"])]
        if config.get('asr'):
            asr = config['asr']
            command += ['--asr-model', asr['model'], '--asr-batch-size', str(asr.get('batch_size', 8)),
                        '--asr-max-new-tokens', str(asr.get('max_new_tokens', 128)),
                        '--asr-language', asr.get('language', 'English')]
        if config.get('speaker_contrast'):
            command.append('--speaker-contrast')
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        if device_index is not None:
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            env['CUDA_VISIBLE_DEVICES'] = (visible.split(',')[device_index].strip()
                                           if visible else str(device_index))
            for name in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
                env.pop(name, None)
        if not config.get('enrollment_reward', True):
            command.append('--omit-enrollment-reward')
        if config.get('nisqa'):
            nq = config['nisqa']
            command.extend(['--nisqa-root', nq['root'], '--nisqa-batch-size', str(nq['batch_size'])])
            if nq.get('optional_packages'):
                command.extend(['--nisqa-optional-packages', nq['optional_packages']])
            env.update(MPLBACKEND='Agg', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
        if config.get('estoi'):
            command.append('--estoi-reward')
        self.process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1)
        try:
            ready = self.receive()
            if not ready.get("ready"):
                raise RuntimeError(f"Reward worker did not initialize: {ready}")
            if tuple(ready.get('reward_names', names)) != names:
                raise RuntimeError('Reward worker/trainer component order differs')
            print(f"Reward backend ready: {ready['providers']}", flush=True)
            if config.get('asr'):
                print('Reward ASR: Qwen3-ASR; reference=clean_crop_asr; metric=WER proxy', flush=True)
        except BaseException:
            self.close()
            raise

    def receive(self):
        if not select.select([self.process.stdout], [], [], 600)[0]:
            raise TimeoutError("Reward worker timed out; inspect reward_backend.log")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Reward worker exited; inspect reward_backend.log")
        result = json.loads(line)
        if "error" in result:
            raise RuntimeError(result["error"])
        return result

    def score(self, predictions, targets, enrollments, sample_rate, core=False, interferers=None):
        groups = [("prediction", predictions), ("target", targets), ("enrollment", enrollments)]
        if interferers is not None:
            groups.append(("interferer", interferers))
        return self._request(groups, sample_rate, core=core)

    def enrollment_margins(self, predictions, positive, negative, sample_rate):
        groups = [('prediction', predictions), ('positive', positive), ('negative', negative)]
        return self._request(groups, sample_rate, enrollment_margins=True)

    def _request(self, groups, sample_rate, **options):
        arrays = {"sample_rate": sample_rate}
        for name, waves in groups:
            waves = [wave.detach().float().cpu().numpy() for wave in waves]
            lengths = np.array([len(wave) for wave in waves], dtype=np.int64)
            arrays[name] = np.stack([np.pad(wave, (0, int(lengths.max()) - len(wave))) for wave in waves])
            arrays[name + "_lengths"] = lengths
        np.savez(self.arrays, **arrays)
        self.process.stdin.write(json.dumps({"arrays": str(self.arrays), **options}) + "\n")
        self.process.stdin.flush()
        result = self.receive()["rows"]
        self.arrays.unlink()
        if len(result) != len(groups[0][1]):
            raise RuntimeError("Incomplete reward coverage")
        return result

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"stop": true}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.log.close()


def reward_tensor(rows, device):
    return torch.tensor([[row[name] for name in REWARD_NAMES] for row in rows], device=device)


def combine_rewards(raw, scales, weights):
    """Scales are fixed from TRAIN calibration, never estimated from DEV/TEST."""
    if not bool(torch.isfinite(raw).all()) or not bool((scales > 0).all()):
        raise ValueError("Non-finite reward or invalid fixed reward scales")
    return (raw / scales * weights).sum(-1)


@contextmanager
def preserve_rng():
    state = rng_state()
    try:
        yield
    finally:
        restore_rng(state)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def save_adapter(path, system, optimizer, progress, scales, settings):
    state = {name: value.detach().cpu().clone() for name, value in system.model.state_dict().items()
             if "lora_a" in name or "lora_b" in name}
    payload = dict(kind="flowtse_lora_grpo_v1", adapter=state, optimizer=optimizer.state_dict(),
                   progress=progress, scales=scales.cpu(), rng=rng_state(), settings=settings,
                   baseline_config=system.config)
    temporary = Path(str(path) + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def restore_adapter(path, system, optimizer, settings, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["kind"] != "flowtse_lora_grpo_v1" or payload["settings"] != settings:
        raise ValueError("RL resume configuration differs from saved pilot")
    current = system.model.state_dict()
    names = {name for name in current if "lora_a" in name or "lora_b" in name}
    if set(payload["adapter"]) != names:
        raise ValueError("Incomplete LoRA checkpoint")
    with torch.no_grad():
        for name, value in payload["adapter"].items():
            current[name].copy_(value)
    optimizer.load_state_dict(payload["optimizer"])
    restore_rng(payload["rng"])
    return payload["progress"], payload["scales"].to(device)


def make_dataset(base, split, *, training):
    data = deepcopy(base["data"])
    data["seed"] = base["seed"]
    if not training:
        data["segment_seconds"] = None
    dirs = data["train_dirs"] if training else [data["validation_dir"]]
    return PrecomputedLibriMixDataset(dirs, data["metadata_dir"], base["audio"], data, training)


def group_batch(dataset, prompts, group_size, device):
    indices = random.sample(range(len(dataset)), prompts)
    items = [dataset[index] for index in indices]
    batch = move_batch(collate_mixtures(items), device)
    grouped = {name: value.repeat_interleave(group_size, dim=0) for name, value in batch.items()
               if isinstance(value, torch.Tensor)}
    return batch, grouped, indices


def inputs(system, batch):
    mixture, lengths = system.frontend(batch["mixture"], batch["mixture_lengths"])
    enroll, elengths = system.frontend(batch["enrollment"], batch["enrollment_lengths"])
    return mixture, enroll, lengths, elengths


def waves(batch, name):
    return [row[:int(n)] for row, n in zip(batch[name], batch[name + "_lengths"])]


@torch.no_grad()
def decode(system, features, lengths, batch_size=1):
    # The vocoder groups actual frame lengths within each minibatch.
    return [wave.cpu() for i in range(0, len(features), batch_size)
            for wave in system.vocoder(features[i:i+batch_size], lengths[i:i+batch_size])]


def synchronize():
    torch.cuda.synchronize()


def rollout(system, grouped, rl, generator=None, ode=False):
    observed, enroll, lengths, elengths = inputs(system, grouped)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        if ode:
            generated = sample_ode(system.model, observed, enroll, lengths, elengths,
                                   steps=rl["steps"], generator=generator)
            records = []
        else:
            generated, records = sample_window_sde(system.model, observed, enroll, lengths, elengths,
                steps=rl["steps"], start_step=rl["start_step"], window_size=rl["window_size"],
                noise_level=rl["noise_level"], generator=generator)
    return generated, records, (observed, enroll, lengths, elengths)


@torch.no_grad()
def evaluate(system, dataset, indices, client, rl, output, update):
    rows = []
    with preserve_rng():
        for index in indices:
            item = dataset[index]
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                prediction = predict_chunked(system, item["mixture"], item["enrollment"],
                                              seed=system.config["seed"] + index, steps=rl["steps"])
            score = client.score([prediction.waveform], [item["target"]], [item["enrollment"]],
                                  system.config["audio"]["sample_rate"], core=True)[0]
            rows.append(dict(record_index=index, mixture_id=item["mixture_id"],
                             utterance_id=item["utterance_id"], **score))
    means = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key in
             (*REWARD_NAMES, "si_sdr", "estoi")}
    report = dict(update=update, split="DEV", protocol="full_mel_chunks_single_bigvgan",
                  nfe=rl["steps"], items=len(rows), metrics=means, rows=rows)
    write_json(output / f"dev-{update:04d}.json", report)
    print(f"DEV update {update} | {len(rows)} full utterances | " +
          " ".join(f"{key}={value:.4f}" for key, value in means.items()), flush=True)
    return report
