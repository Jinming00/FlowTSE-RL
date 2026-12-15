"""Train AdvantageFlow, GRPO, DPO, Best-of-N and reward-weighted policies."""
import argparse
from copy import deepcopy
from datetime import timedelta
import gc
import json
import math
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
import torch
from torch.func import functional_call
from torch.nn.functional import pad
import yaml

from flowtse_rl.config import load_config
from flowtse_rl.engine import FlowSystem, seed_process
from flowtse_rl.flow import sample_ode
from flowtse_rl.rl import inject_lora, reference_policy
from flowtse_rl.rl_distributed import validation_memory
from flowtse_rl.rl_distributed import (batch_for_rank, check_rank_weights, finish_distributed,
    full_validation, gather, restore_checkpoint, reward_groups, save_checkpoint, sum_tensor, valid_weights)
from flowtse_rl.rl_preference import preference_advantages
from flowtse_rl.rl_training import (RewardClient, combine_rewards, decode, inputs, make_dataset,
                                    reward_names, reward_references, waves, write_json)
from train_rl_alternatives import (advantageflow_update, autocast, collect, flow_dpo_update,
    select_pairs, draw_training_inputs, checked_update)


def pack_pairs(batches, count):
    columns = zip(*[(b['target'], *b['conditions']) for b in batches])
    packed = []
    for tensors in columns:
        if tensors[0].ndim > 1:
            width = max(x.shape[-1] for x in tensors)
            tensors = [pad(x, (0, width - x.shape[-1])) for x in tensors]
        packed.append(torch.cat(tensors)[:2 * count].contiguous().clone())
    return packed


def mine_bank(settings, stage, collect_batch, progress):
    dpo = settings['alternative']
    size, shard_size = dpo['pairs'], dpo['shard_pairs']
    folder = Path(settings['output_dir']) / 'preference_bank'
    folder.mkdir(exist_ok=True)
    shards = sorted(folder.glob('shard-*.pt'))
    counts = [min(shard_size, size - first) for first in range(0, size, shard_size)]
    expected = [folder / f'shard-{i:05d}.pt' for i in range(len(counts))]
    if shards != expected[:len(shards)]:
        raise ValueError('Non-contiguous Flow DPO preference bank')
    next_batch = 0
    if shards:
        last = torch.load(shards[-1], map_location='cpu', weights_only=True)
        if last['pairs'] != counts[len(shards)-1] or last['identity'] != dpo:
            raise ValueError('Flow DPO bank does not match this recipe')
        next_batch = last['next_rollout']
        del last
    if next_batch:
        print(f'Flow DPO restored {sum(counts[:len(shards)])}/{size} preference pairs', flush=True)
    for shard_index in range(len(shards), len(counts)):
        batches, found, consecutive_empty = [], 0, 0
        count = counts[shard_index]
        while found < count:
            target, conditions, rewards, report = collect_batch(next_batch)
            next_batch += 1
            if not len(rewards):
                consecutive_empty += 1
                if consecutive_empty >= 100:
                    raise RuntimeError('100 consecutive invalid DPO candidate batches')
                continue
            consecutive_empty = 0
            pairs = select_pairs(target, conditions, rewards, report)
            batches.append(pairs)
            found += len(pairs['reward_gap'])
        source = stage / 'unpublished-pairs.pt'
        torch.save(dict(pairs=count, next_rollout=next_batch, identity=dpo,
                        tensors=pack_pairs(batches, count), provenance=[
                            dict(rollout=b['rollout'], reward_gap=b['reward_gap']) for b in batches]), source)
        source.replace(expected[shard_index])
        total = sum(counts[:shard_index+1])
        write_json(stage/'progress.json', dict(progress, phase='mining', pairs_ready=total,
                    candidates_scored=next_batch * settings['rl']['prompts_per_batch'] * settings['rl']['group_size']))
        print(f'Flow DPO mined {total}/{size} preference pairs', flush=True)
    progress['mining_rollouts'] = next_batch
    return list(zip(expected, counts))


def reused_bank(settings, scale_record):
    """Open the completed SFT-mined bank without modifying its archive."""
    alt = settings['alternative']
    root = Path(alt['bank_source']).resolve()
    if root == Path(settings['output_dir']).resolve():
        raise ValueError('A reused bank must belong to a separate archived experiment')
    original = json.loads((root/'config.json').read_text())
    complete = json.loads((root/'COMPLETE.json').read_text())
    identity = original['alternative']
    if not complete['completed'] or identity['method'] != 'flow_dpo':
        raise ValueError('Expected a completed Flow DPO source bank')
    if any(original[key] != settings[key] for key in ('seed','checkpoint','reward')):
        raise ValueError('DPO bank initialization or reward definition differs')
    for key in ('steps','prompts_per_batch','group_size','lora_rank','lora_alpha'):
        if original['rl'][key] != settings['rl'][key]:
            raise ValueError(f'DPO bank sampling configuration differs in {key}')
    for key in ('pairs','shard_pairs','vocoder_batch'):
        if identity[key] != alt[key]:
            raise ValueError(f'DPO bank identity differs in {key}')
    if json.loads((root/'reward-scales.json').read_text()) != scale_record:
        raise ValueError('DPO bank reward normalization differs')
    counts = [min(alt['shard_pairs'],alt['pairs']-offset)
              for offset in range(0,alt['pairs'],alt['shard_pairs'])]
    folder = root/'preference_bank'
    paths = [folder/f'shard-{i:05d}.pt' for i in range(len(counts))]
    if sorted(folder.glob('shard-*.pt')) != paths or any(p.stat().st_size <= 0 for p in paths):
        raise ValueError('DPO source bank is incomplete')
    return list(zip(paths,counts)), identity


def reward_gap_values(shard):
    """Match pack_pairs: flatten rollout order, then discard overshoot at shard end."""
    values = []
    for entry in shard['provenance']:
        gaps = entry['reward_gap']
        groups = entry['rollout']['combined_rewards']
        if len(gaps) != len(groups) or len(gaps) != entry['rollout']['valid_groups']:
            raise ValueError('Reward gap provenance does not match valid groups')
        for gap, scores in zip(gaps, groups):
            if (not math.isfinite(gap) or gap <= 0 or not scores
                    or not all(math.isfinite(x) for x in scores)
                    or not math.isclose(gap, max(scores)-min(scores), rel_tol=1e-6, abs_tol=1e-6)):
                raise ValueError('Invalid archived preference reward gap')
        values.extend(gaps)
    if len(values) < shard['pairs']:
        raise ValueError('Missing reward gap provenance')
    return values[:shard['pairs']]


def dpo_batches(shards, batch_size, passes, seed, completed, bank_identity=None, *,
                with_reward_gaps=False):
    for pass_index in range(passes):
        order = list(shards)
        random.Random(seed + pass_index).shuffle(order)
        for path, count in order:
            steps = count // batch_size
            if completed >= steps:
                completed -= steps
                continue
            shard = torch.load(path, map_location='cpu', weights_only=True)
            if shard['pairs'] != count or any(len(x) != 2*count for x in shard['tensors']):
                raise ValueError(f'Incomplete preference shard {path.name}')
            if bank_identity is not None and shard['identity'] != bank_identity:
                raise ValueError(f'Preference shard identity differs: {path.name}')
            gaps = torch.tensor(reward_gap_values(shard), dtype=torch.float32) if with_reward_gaps else None
            ids = torch.randperm(count, generator=torch.Generator().manual_seed(seed + pass_index))
            for start in range(completed * batch_size, count, batch_size):
                pairs = ids[start:start + batch_size] * 2
                rows = torch.stack((pairs, pairs + 1), dim=1).flatten()
                batch = [x.index_select(0, rows) for x in shard['tensors']]
                if gaps is not None:
                    batch.append(gaps.index_select(0, ids[start:start + batch_size]))
                yield batch
            completed = 0


def distributed_advantages(combined, eligible, margin, world, raw):
    """Normalize over all valid candidates and compensate for DDP grad averaging."""
    group_size = combined.shape[1]
    mask,count,loss_scale = valid_weights(eligible,group_size,world)
    if not float(count):
        return None
    combined = combined.masked_fill(~eligible[:,None],0.)
    centered = combined-combined.mean(1,keepdim=True)
    scale = (sum_tensor(centered.square().sum())/count).sqrt()
    advantage, anchor = preference_advantages(combined,margin,scale=scale)
    means = sum_tensor((raw*mask[:,None]).sum(0))/count
    return advantage,anchor,mask,loss_scale,int(count)//group_size,means.tolist()


@torch.no_grad()
def collect_rank(system, policy, dataset, client, settings, scales, weights, rank, world):
    rl,alt = settings['rl'],settings['alternative']
    grouped,_ = batch_for_rank(dataset,rl['prompts_per_batch'],rl['group_size'],rank,world,system.device)
    conditions = inputs(system,grouped)
    with autocast():
        generated = sample_ode(policy,*conditions,steps=rl['steps'])
    rows = client.score(decode(system,generated,grouped['mixture_lengths'],alt['vocoder_batch']),
                        waves(grouped,'target'),waves(grouped,'enrollment'),system.config['audio']['sample_rate'],
                        **reward_references(grouped))
    raw,finite = reward_groups(rows,rl['prompts_per_batch'],rl['group_size'],system.device,
                               reward_names(settings['reward']))
    combined = combine_rewards(raw,scales,weights).reshape(rl['prompts_per_batch'],rl['group_size'])
    eligible = finite & ((combined.amax(1)-combined.amin(1))>1e-6)
    return generated,conditions,distributed_advantages(combined,eligible,alt['margin'],world,raw)


def run(config):
    settings = yaml.safe_load(config.read_text())
    rl, alt = settings['rl'], settings['alternative']
    method = alt['method']
    accelerator = Accelerator(mixed_precision='bf16', gradient_accumulation_steps=1,
        kwargs_handlers=[DistributedDataParallelKwargs(broadcast_buffers=False),
                         InitProcessGroupKwargs(timeout=timedelta(hours=2))])
    rank,world = accelerator.process_index,accelerator.num_processes
    if (method not in ( 'advantageflow', 'flow_dpo', 'grpo', 'flow_dpo_online', 'best_of_n', 'reward_weighted') or accelerator.device.type != 'cuda'
            or world != settings['distributed']['gpus'] or torch.cuda.device_count()!=world
            or (method != 'advantageflow' and world!=1)):
        raise ValueError('The selected preference recipe has an invalid CUDA world size')
    torch.cuda.set_device(accelerator.device.index if accelerator.device.index is not None else 0)
    if method == 'flow_dpo':
        batch = alt['pair_batch']
        budget = alt['pairs'] * alt['passes'] // batch
        if (alt['pairs'] % batch or alt['shard_pairs'] % batch
                or not 0 < rl['max_updates'] <= budget
                or ('bank_source' not in alt and budget != rl['max_updates'])):
            raise ValueError('Flow DPO pair budget does not match optimizer updates')
    elif any(n % rl['updates_per_rollout'] for n in
             (rl['max_updates'], rl['save_every'], settings['validation']['every_updates'])):
        raise ValueError('AdvantageFlow boundaries must align to whole rollouts')
    output = Path(settings['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    rank_output = output/f'rank-{rank:02d}' if world>1 else output
    rank_output.mkdir(exist_ok=True)
    base = load_config(config.parent / settings['baseline_config'])
    settings['validation']['scoring']['transcripts_json'] = str(Path(base['data']['asr_reference_dir']) / 'dev.json')
    seed = settings['seed']
    torch.set_num_threads(4)
    seed_process(seed)
    checkpoint = torch.load(settings['checkpoint'], map_location='cpu', mmap=True, weights_only=False)
    for key in ('model', 'audio', 'flow', 'inference'):
        base[key] = deepcopy(checkpoint['hyper_parameters']['config'][key])
    base['seed'] = seed
    base['vocoder'] = {'checkpoint_dir': base['vocoder']['checkpoint_dir']}
    system = FlowSystem(base)
    system.load_state_dict(checkpoint['state_dict'], strict=True)
    initialization = dict(checkpoint=settings['checkpoint'], completed_epoch=int(checkpoint['epoch']) + 1,
                          sft_global_step=int(checkpoint['global_step']))
    del checkpoint
    system.to(accelerator.device).eval()
    model = system.model
    parameterization = alt.get('parameterization', 'lora')
    sft_reference = None
    if parameterization == 'full' and method in ('advantageflow','grpo','flow_dpo_online','best_of_n','reward_weighted') and world == 1:
        # Recreate the immutable teacher from the original SFT on every restart,
        # before restoration of any trained policy or optimizer state.
        sft_reference = deepcopy(model).eval().requires_grad_(False)
        model.requires_grad_(True)
    elif parameterization == 'lora':
        inject_lora(model, rl['lora_rank'], rl['lora_alpha'])
    else:
        raise ValueError('Unsupported policy parameterization for this method')
    if sft_reference is not None:
        initialization.update(parameterization='full', trainable_parameters=sum(p.numel() for p in model.parameters()),
                              frozen_reference_parameters=sum(p.numel() for p in sft_reference.parameters()))
    named = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if 'train_data' in alt:
        initialization.update(parameterization=parameterization,
            trainable_parameters=sum(v.numel() for v in named.values()),
            reference_trainable_parameters=0 if sft_reference is None else
                sum(v.numel() for v in sft_reference.parameters() if v.requires_grad),
            reference_policy='independent_frozen_sft' if sft_reference is not None else 'disable_lora')
    optimizer = torch.optim.AdamW(named.values(), lr=rl['learning_rate'], weight_decay=0.)
    training_policy = model
    if world>1:
        training_policy,optimizer = accelerator.prepare(model,optimizer)
        training_policy.eval()
        system.model = accelerator.unwrap_model(training_policy)
        seed_process(seed+rank*100003)
    ema = {k: v.detach().clone() for k,v in named.items()} if method == 'advantageflow' else None
    if 'train_data' in alt:
        # LoRA construction consumes RNG; start both parameterizations on the same stream.
        seed_process(seed)
        train_base = deepcopy(base)
        train_base['data'].update(alt['train_data'])
        train = make_dataset(train_base, 'train', training=True)
        if len(train) != alt['train_items']:
            raise ValueError('Unexpected TRAIN dataset size')
    else:
        train = make_dataset(base, 'train', training=True)
    dev = make_dataset(base, 'dev', training=False)
    if settings['reward'].get('speaker_contrast'):
        if world != 1 or 'bank_source' in alt:
            raise ValueError('Speaker-contrast reward needs single-GPU online collection')
        train.load_interferer = True
        calibration = alt.get('speaker_contrast_calibration')
        if calibration and not Path(alt['reward_scales']).exists():
            from flowtse_rl.rl_speaker_contrast import calibrate
            calibrate(system, train, settings, Path(calibration['base_scales']),
                      Path(alt['reward_scales']), calibration['batches'])
    scale_path = Path(alt['reward_scales'])
    if alt.get('estimate_train_scales') and not scale_path.exists():
        from flowtse_rl.rl_reward_scales import estimate_scales
        scale_path = output/'reward-scales.json'
        if not scale_path.exists():
            estimate_scales(system, train, settings, scale_path)
    scale_record = json.loads(scale_path.read_text())
    if tuple(scale_record['names']) != reward_names(settings['reward']):
        raise ValueError('Reward calibration does not match the preference recipe')
    bank = reused_bank(settings,scale_record) if 'bank_source' in alt else None
    scales = torch.tensor(scale_record['scales'], device=accelerator.device)
    weights = torch.tensor(settings['reward']['weights'], device=accelerator.device)
    progress = dict(updates=0, rollouts=0, prompts_seen=0, valid_prompts_seen=0, train_items=len(train),
                    checkpoint_generation=0, last_validation_update=-1)
    restored, previous_scales = restore_checkpoint(system, optimizer, settings, output, accelerator, ema=ema)
    if restored is not None:
        if not torch.equal(scales, previous_scales):
            raise ValueError('Frozen reward scale differs from the checkpoint')
        progress = restored
    if accelerator.is_main_process:
        write_json(output/'initialization.json', initialization)
        write_json(output/'config.json', settings)
        write_json(output/'reward-scales.json', scale_record)
        if bank is not None:
            write_json(output/'preference-bank.json',dict(source=alt['bank_source'],pairs=alt['pairs'],
                shards=len(bank[0]),source_identity=bank[1],read_only=True,seed=seed))
        print(f'{method} initialized | {world} GPU | {progress["updates"]}/{rl["max_updates"]} updates', flush=True)
    tracker = None
    if accelerator.is_main_process and settings['train'].get('wandb'):
        from flowtse_rl.utils.wandb import create_native_run
        from flowtse_rl.rl_wandb import run_config
        tracker = create_native_run(run_config(settings, base))

    def policy(*args):
        return functional_call(model, ema, args) if ema is not None else model(*args)

    def save():
        save_checkpoint(system, optimizer, progress, scales, settings, output, accelerator, ema=ema)

    validation_interval = settings['validation']['every_updates']
    client = None
    ipc_base = Path('/dev/shm')
    if not ipc_base.is_dir() or shutil.disk_usage(ipc_base).free < (64 << 20):
        ipc_base = Path('/tmp')
    with TemporaryDirectory(prefix='flowtse-rl-', dir=ipc_base) as ipc:
        def reward_client():
            nonlocal client
            if client is None:
                client = RewardClient(settings['reward'], rank_output, device_index=accelerator.local_process_index)
                client.arrays = Path(ipc) / 'reward_input.npz'
            return client

        def collect_batch(index):
            client = reward_client()
            if world>1:
                return collect_rank(system,policy,train,client,settings,scales,weights,rank,world)
            diagnostic = (progress.setdefault('rollout_diagnostics', {})
                          if method == 'advantageflow' and alt.get('log_rollout_diagnostics') else None)
            return collect(system, policy, train, client, settings, seed+1000+index, scales, weights,
                           vocoder_batch_size=alt['vocoder_batch'],
                           allow_empty=method=='advantageflow' or (method=='flow_dpo' and bool(settings['reward'].get('asr'))),
                           diagnostic_totals=diagnostic)

        def close_rewards():
            nonlocal client
            if client is not None:
                client.close()
                client = None

        def validate():
            close_rewards()
            if getattr(system.vocoder, 'speaker_encoder', None) is not None:
                system.vocoder.speaker_encoder.cpu()
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            u = progress['updates']
            with validation_memory(sft_reference, optimizer):
                report = full_validation(system, dev, settings, output, u, accelerator)
            progress['last_validation_update'] = u
            if tracker:
                tracker.log(dict(report['metrics'], epoch=progress['prompts_seen']/len(train), optimizer_step=u))
            save()

        def finish_step(loss, norm, extra):
            u = progress['updates']
            if u % settings['train']['log_interval'] == 0 or u == rl['max_updates']:
                mean_loss = float(sum_tensor(loss.detach().clone())/world)
                if accelerator.is_main_process:
                    record = dict(update=u, loss=mean_loss, gradient_norm=norm, **extra)
                    with (output/'train.jsonl').open('a') as log:
                        log.write(json.dumps(record, allow_nan=False)+'\n')
                    write_json(output/'progress.json', dict(progress, phase='updates', latest=record))
                    print(f'{method} {u}/{rl["max_updates"]} | loss {record["loss"]:.5f}', flush=True)
                    if tracker:
                        tracker.log({'epoch': progress['prompts_seen']/len(train), 'optimizer_step': u,
                                     'train/loss': record['loss'], 'train/learning_rate': rl['learning_rate']})
            if u % rl['save_every'] == 0 or u == rl['max_updates']:
                save()
            if u % validation_interval == 0 or u == rl['max_updates']:
                validate()

        try:
            if progress['last_validation_update'] < progress['updates'] and (
                    progress['updates'] % validation_interval == 0 or progress['updates'] == rl['max_updates']):
                validate()
            if method in ('grpo','flow_dpo_online','best_of_n','reward_weighted'):
                from flowtse_rl.rl_online import train_online
                train_online(system, sft_reference, train, settings, optimizer, list(named.values()),
                             scales, weights, progress, reward_client, finish_step)
            elif method == 'advantageflow':
                consecutive_empty = 0
                while progress['updates'] < rl['max_updates']:
                    sample_weights,loss_scale = None,1.
                    if world>1:
                        target,conditions,result = collect_batch(progress['rollouts'])
                        if result is None:
                            progress['rollouts'] += 1
                            progress['prompts_seen'] += rl['prompts_per_batch']*world
                            consecutive_empty += 1
                            if consecutive_empty>=100:
                                raise RuntimeError('100 consecutive globally invalid AdvantageFlow batches')
                            continue
                        advantage,anchor,sample_weights,loss_scale,valid_groups,reward_means = result
                    else:
                        target,conditions,rewards,report = collect_batch(progress['rollouts'])
                        if not report['valid_groups']:
                            progress['rollouts'] += 1
                            progress['prompts_seen'] += rl['prompts_per_batch']
                            consecutive_empty += 1
                            if consecutive_empty >= 100:
                                raise RuntimeError('100 consecutive invalid or tied AF rollout batches')
                            continue
                        advantage,anchor = preference_advantages(rewards,alt['margin'])
                        valid_groups,reward_means = report['valid_groups'],report['raw_reward_means']
                    align = None
                    consecutive_empty = 0
                    for _ in range(rl['updates_per_rollout']):
                        loss, norm = advantageflow_update(model, policy, target, conditions, advantage, anchor,
                            alt['reference_weight'], optimizer, list(named.values()), rl['gradient_clip'],
                            policy_model=training_policy,sample_weights=sample_weights,loss_scale=loss_scale,align=align,
                            reference_model=sft_reference,candidate_microbatch=alt.get('candidate_microbatch'))
                        progress['updates'] += 1
                    with torch.no_grad():
                        for key, value in named.items():
                            ema[key].lerp_(value, 1-alt['ema'])
                    progress['rollouts'] += 1
                    progress['prompts_seen'] += rl['prompts_per_batch']*world
                    progress['valid_prompts_seen'] += valid_groups
                    del target,conditions,advantage,anchor
                    if world>1 and progress['updates']==settings['train'].get('preflight_updates',20):
                        difference=check_rank_weights(system.model,accelerator)
                        rows=gather(dict(rank=rank,device=str(accelerator.device),
                            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                            max_weight_difference=difference))
                        if accelerator.is_main_process:
                            write_json(output/'four-gpu-preflight.json',dict(update=progress['updates'],ranks=rows,passed=True))
                    extra = {'reward_means':reward_means}
                    finish_step(loss,norm,extra)
            elif progress['updates'] < rl['max_updates']:
                if bank is None:
                    shards = mine_bank(settings,output,collect_batch,progress)
                    identity = None
                else:
                    shards,identity = bank
                    progress['mining_rollouts'] = 0
                    progress['reused_preference_pairs'] = alt['pairs']
                    label = "Flow DPO"
                    print(f'{label} reusing {alt["pairs"]} archived preference pairs',flush=True)
                close_rewards()
                for target, *conditions in dpo_batches(shards, alt['pair_batch'], alt['passes'], seed,
                        progress['updates'], bank_identity=identity):
                    loss, logits, norm = flow_dpo_update(model, target.to(system.device), conditions,
                        alt['beta'], optimizer, list(named.values()), rl['gradient_clip'],
                        check_initial=progress['updates'] == 0)
                    extra = {'mean_logit': float(logits.mean())}
                    progress['updates'] += 1
                    progress['prompts_seen'] += alt['pair_batch']
                    finish_step(loss, norm, extra)
                    if progress['updates']==rl['max_updates']:
                        break
            if progress['updates'] != rl['max_updates'] or progress['last_validation_update'] != rl['max_updates']:
                raise RuntimeError('Preference job did not complete the update and validation budget')
            if accelerator.is_main_process:
                write_json(output/'COMPLETE.json', dict(progress, completed=True, method=method,
                                                        validation_items=settings['validation']['items']))
        finally:
            close_rewards()
            if tracker:
                tracker.finish()
    finish_distributed(accelerator)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    run(parser.parse_args().config.resolve())
