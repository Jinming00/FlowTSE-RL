"""Distributed rollouts, local policy checkpoints and full DEV scoring."""
from contextlib import contextmanager
from copy import deepcopy
from datetime import timedelta
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import uuid

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs

from .config import load_config
from .data import collate_mixtures
from .engine import FlowSystem, move_batch, seed_process
from .inference import predict_chunked
from .rl import grpo_loss, group_advantages, inject_lora
from .rl_training import RewardClient, combine_rewards, decode, inputs, make_dataset, reward_names, rollout, waves, write_json


NAMES = ('dnsmos_ovrl','pesq','enrollment_similarity')
METRICS = dict(si_sdr='sisdr',pesq='pesq',estoi='estoi',dnsmos_ovrl='OVRL',
               dnsmos_sig='SIG',dnsmos_bak='BAK',dnsmos_p808='P808_MOS',wer='wer',cer='cer',
               speaker_similarity='sim',wespeaker_similarity='sim_wespeaker',
               enrollment_similarity='enrollment_similarity')


def gather(value):
    if not dist.is_initialized():
        return [value]
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result,value)
    return result


def sum_tensor(value):
    if dist.is_initialized():
        dist.all_reduce(value)
    return value


def local_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def set_local_rng(value):
    random.setstate(value['python']);np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch']);torch.cuda.set_rng_state(value['cuda'])


@contextmanager
def rng_preserved():
    state=local_rng()
    try:
        yield
    finally:
        set_local_rng(state)


def signature(settings):
    rl={k:v for k,v in settings['rl'].items() if k not in ('max_updates','save_every','calibration_batches')}
    identity=dict(seed=settings['seed'],checkpoint=settings['checkpoint'],distributed=settings['distributed'],
                  rl=rl,reward=settings['reward'],validation=settings['validation'])
    if 'alternative' in settings:
        identity['alternative']=settings['alternative']
    return identity


def checkpoint_kind(settings):
    if settings.get('alternative', {}).get('parameterization') == 'full':
        if settings['alternative'].get('method') in ('grpo', 'flow_dpo_online', 'best_of_n', 'reward_weighted'):
            return 'flowtse_full_online_v1'
        return ('flowtse_full_af_v1' if settings['alternative'].get('method') == 'advantageflow'
                else 'flowtse_full_direct_v1')
    return ('flowtse_lora_preference_v1' if 'alternative' in settings
            else 'flowtse_lora_grpo_distributed_v1')


def make_learning_rate(rl):
    """Return the LR for the next step given the number of completed updates."""
    initial = rl['learning_rate']
    schedule = rl.get('lr_schedule')
    if schedule is None:
        return lambda completed_updates: initial
    if not isinstance(schedule, dict) or schedule.get('type') != 'cosine':
        raise ValueError('rl.lr_schedule must specify type: cosine')
    floor = schedule.get('minimum_lr')
    decay_updates = schedule.get('decay_updates')
    if (type(initial) not in (int, float) or not math.isfinite(initial)
            or type(floor) not in (int, float) or not math.isfinite(floor)
            or not 0 < floor <= initial
            or type(decay_updates) is not int or decay_updates < 2):
        raise ValueError('Cosine RL requires 0 < minimum_lr <= learning_rate and decay_updates >= 2')

    def cosine(completed_updates):
        # Updates 1 and decay_updates use the two endpoints. The horizon is
        # part of the checkpoint signature, independent of max_updates.
        if completed_updates >= decay_updates - 1:
            return floor
        fraction = completed_updates / (decay_updates - 1)
        return floor + (initial - floor) * (0.5 + 0.5 * math.cos(math.pi * fraction))

    return cosine


def reward_groups(rows,prompts,group_size,device,names=NAMES):
    raw=torch.tensor([[float(row.get(n)) if row.get(n) is not None else float('nan') for n in names]
                      for row in rows],device=device)
    finite=torch.isfinite(raw).all(-1).reshape(prompts,group_size).all(-1)
    return raw.nan_to_num(),finite


def valid_weights(eligible,group_size,world):
    weights=eligible.repeat_interleave(group_size).float()
    count=sum_tensor(weights.sum().detach().clone())
    # DDP averages rank gradients; this restores the global VALID-candidate mean.
    scale=world*len(weights)/float(count) if float(count)>0 else 0.
    return weights,count,scale


def batch_for_rank(dataset,prompts,group_size,rank,world,device):
    positions=random.sample(range(len(range(rank,len(dataset),world))),prompts)
    indices=[rank+position*world for position in positions]
    batch=move_batch(collate_mixtures([dataset[i] for i in indices]),device)
    grouped={k:v.repeat_interleave(group_size,0) for k,v in batch.items() if isinstance(v,torch.Tensor)}
    return grouped,indices


def save_checkpoint(system,optimizer,progress,scales,settings,output,accelerator,ema=None):
    progress['checkpoint_generation']+=1
    states=gather(local_rng())
    if accelerator.is_main_process:
        folder=output/'checkpoints';folder.mkdir(exist_ok=True)
        filename=f"checkpoint-u{progress['updates']:08d}-v{progress['checkpoint_generation']:06d}.pt"
        payload=dict(kind=checkpoint_kind(settings),global_step=progress['updates'],
            epoch=progress['prompts_seen']/progress['train_items'],progress=dict(progress),settings=settings,
            signature=signature(settings),world_size=accelerator.num_processes,rank_rngs=states,
            optimizer=optimizer.state_dict(),scales=scales.cpu(),baseline_config=system.config)
        if payload['kind'] in ('flowtse_full_direct_v1', 'flowtse_full_af_v1', 'flowtse_full_online_v1'):
            payload['model'] = {n:v.detach().cpu() for n,v in system.model.state_dict().items()}
        else:
            payload['adapter'] = {n:v.detach().cpu().clone() for n,v in system.model.state_dict().items() if 'lora_' in n}
        if ema is not None:
            payload['ema']={name:value.detach().cpu().clone() for name,value in ema.items()}
        path=folder/filename;temporary=path.with_suffix('.tmp')
        torch.save(payload,temporary);temporary.replace(path)
        write_json(output/'checkpoint-latest.json',dict(path=str(path),bytes=path.stat().st_size,
            global_step=progress['updates'],generation=progress['checkpoint_generation']))
    accelerator.wait_for_everyone()


def restore_checkpoint(system,optimizer,settings,output,accelerator,ema=None):
    path=None
    if accelerator.is_main_process:
        checkpoints = sorted((output/'checkpoints').glob('checkpoint-u*-v*.pt'))
        if checkpoints:
            path = str(checkpoints[-1])
    path=gather(path)[0]
    if path is None:return None,None
    payload=torch.load(path,map_location='cpu',weights_only=False)
    if (payload.get('kind')!=checkpoint_kind(settings) or payload['signature']!=signature(settings)
            or payload['world_size']!=accelerator.num_processes):
        raise ValueError('RL resume signature/world size mismatch')
    if settings['rl']['max_updates']<payload['global_step']:
        raise ValueError('Requested budget precedes saved update')
    with torch.no_grad():
        if payload['kind'] in ('flowtse_full_direct_v1', 'flowtse_full_af_v1', 'flowtse_full_online_v1'):
            system.model.load_state_dict(payload['model'], strict=True)
        else:
            current=system.model.state_dict()
            if set(payload['adapter'])!={n for n in current if 'lora_' in n}:
                raise ValueError('Incomplete LoRA adapter checkpoint')
            for name,value in payload['adapter'].items():current[name].copy_(value)
        if ema is not None:
            if set(payload.get('ema', {})) != set(ema):
                raise ValueError('Incomplete AdvantageFlow EMA checkpoint')
            for name,value in payload['ema'].items():ema[name].copy_(value)
    optimizer.load_state_dict(payload['optimizer'])
    progress=payload['progress'];scales=payload['scales'].to(accelerator.device)
    set_local_rng(payload['rank_rngs'][accelerator.process_index])
    del payload
    accelerator.wait_for_everyone()
    return progress,scales


def isolated_environment(device_index):
    env=dict(os.environ)
    visible=env.get('CUDA_VISIBLE_DEVICES')
    env['CUDA_VISIBLE_DEVICES']=visible.split(',')[device_index].strip() if visible else str(device_index)
    for name in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
        env.pop(name,None)
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return env


def full_validation(system,dev,settings,output,update,accelerator):
    rank=accelerator.process_index;world=accelerator.num_processes
    selection=settings['validation'].get('indices',list(range(min(settings['validation']['items'],len(dev)))))
    if len(set(selection))!=len(selection) or any(i<0 or i>=len(dev) for i in selection):
        raise ValueError('Invalid fixed DEV selection')
    if not selection or len(selection)<world:raise ValueError('Validation subset is too small')
    # A resumed attempt never overwrites partial evidence from an interrupted run.
    token=gather(uuid.uuid4().hex[:8] if rank==0 else None)[0]
    root=output/'validation'/f'u{update:08d}-{token}'
    folder=root/f'rank-{rank:02d}';audio=folder/'audio';audio.mkdir(parents=True)
    (folder/'enrollment').mkdir()
    records=[];started=time.perf_counter()
    with rng_preserved(),torch.no_grad():
        for index in selection[rank::world]:
            item=dev[index]
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                predicted=predict_chunked(system,item['mixture'],item['enrollment'],
                                           seed=settings['seed']+index,steps=settings['rl']['steps'])
            stem=f"{item['mixture_id']}__target-{item['utterance_id']}"
            if predicted.waveform.numel()!=item['target'].numel():raise ValueError('Validation lost samples')
            for suffix,wave in [('pred',predicted.waveform),('ref',item['target'])]:
                sf.write(audio/f'{stem}_{suffix}.wav',wave.detach().float().cpu().numpy(),
                         system.config['audio']['sample_rate'],subtype='FLOAT')
            sf.write(folder/'enrollment'/f'{stem}_enr.wav',item['enrollment'].float().cpu().numpy(),
                     system.config['audio']['sample_rate'],subtype='FLOAT')
            records.append(dict(record_index=index,filename=stem+'_ref.wav',samples=item['target'].numel()))
        write_json(folder/'inference.json',records)
        write_json(folder/'options.json',settings['validation']['scoring'])
        gc.collect();torch.cuda.empty_cache()
        with (folder/'scoring.log').open('w') as log:
            subprocess.run([settings['reward']['python'],'-m','flowtse_rl.rl_validation_score',
                '--folder',str(folder)],cwd=Path(__file__).resolve().parents[1],
                env=isolated_environment(accelerator.local_process_index),stdout=log,stderr=subprocess.STDOUT,
                check=True,timeout=7200)
        with (folder/'scores/_results.csv').open() as stream:rows=list(csv.DictReader(stream))
        expected={r['filename'] for r in records}
        if len(rows)!=len(expected) or {r['filename'] for r in rows}!=expected:
            raise RuntimeError('Validation scorer ID/row coverage mismatch')
        local_report=json.loads((folder/'scores/summary.json').read_text())
        payload=dict(rows=rows,indices=[r['record_index'] for r in records],coverage=local_report['coverage'])
    shards=gather(payload)
    result=None
    if accelerator.is_main_process:
        all_rows=[row for shard in shards for row in shard['rows']]
        all_ids=[index for shard in shards for index in shard['indices']]
        if sorted(all_ids)!=selection or len({r['filename'] for r in all_rows})!=len(selection):
            raise RuntimeError('Distributed validation omitted or duplicated IDs')
        metrics={};coverage={}
        for name,column in METRICS.items():
            values=[]
            for row in all_rows:
                try:value=float(row.get(column,''))
                except (TypeError,ValueError):continue
                if math.isfinite(value):values.append(value)
            eligible=sum(shard['coverage'][name]['eligible'] for shard in shards)
            coverage[name]=dict(eligible=eligible,finite=len(values),failed=eligible-len(values),
                                skipped=len(selection)-eligible)
            if len(values)!=eligible or not values:
                raise RuntimeError(f'Incomplete full validation metric {name}: {len(values)}/{eligible}')
            metrics['val/'+name]=sum(values)/len(values)
        result=dict(update=update,items=len(selection),rank_counts=[len(s['indices']) for s in shards],
                    metrics=metrics,coverage=coverage,seconds=time.perf_counter()-started,
                    nfe=settings['rl']['steps'],protocol='full_mel_flow_chunks_single_bigvgan_v1')
        if settings['validation'].get('hard_reference'):
            from .rl_hard_dev import hard_dev_report
            result['sft_hard_dev'] = hard_dev_report(all_rows, settings['validation']['hard_reference'])
        write_json(root/'report.json',result)
        write_json(output/f'validation-u{update:08d}.json',result)
        print(f"Full DEV u{update} | {len(selection)} pairs | PESQ {metrics['val/pesq']:.4f} "
              f"OVRL {metrics['val/dnsmos_ovrl']:.4f} WER {metrics['val/wer']:.4f} | "
              f"{result['seconds']:.1f}s",flush=True)
    result=gather(result)[0]
    accelerator.wait_for_everyone()
    return result


@torch.no_grad()
def check_rank_weights(model,accelerator):
    vector=torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])
    reference=vector.clone()
    if dist.is_initialized():dist.broadcast(reference,src=0)
    error=(vector-reference).abs().max()
    if dist.is_initialized():dist.all_reduce(error,op=dist.ReduceOp.MAX)
    if float(error)>1e-7:raise RuntimeError('LoRA policies diverged between ranks')
    return float(error)


def finish_distributed(accelerator):
    """Close native-W&B training without Accelerate's uninitialized trackers."""
    accelerator.wait_for_everyone()
    if dist.is_initialized():
        dist.destroy_process_group()


@contextmanager
def validation_memory(reference, optimizer):
    """Keep the supervised reference and full Adam moments off the scoring GPU."""
    if reference is None:
        yield
        return
    device = next(reference.parameters()).device
    moved = []
    try:
        reference.cpu()
        for state in optimizer.state.values():
            for name, value in state.items():
                if torch.is_tensor(value) and value.is_cuda:
                    state[name] = value.cpu()
                    moved.append((state, name, value.device))
        if moved:
            del value
        torch.cuda.empty_cache()
        yield
    finally:
        for state, name, original_device in moved:
            state[name] = state[name].to(original_device)
        reference.to(device)
