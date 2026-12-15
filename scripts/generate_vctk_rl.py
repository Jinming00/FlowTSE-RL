"""Prepare a mic1 VCTK + WHAM train set for the unmodified LibriMix reader.

Min-mode cropping, joint peak gain and SIR/SNR scaling follow the local
generate_vctk2mix.py recipe. The enrollment CSV maps one unique target per mix.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import unicodedata

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def normalized(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace("'", '').replace('’', '')
    return ' '.join(re.findall(r'[^\W_]+', text, flags=re.UNICODE))


def load_audio(path, rate):
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != rate:
        g = math.gcd(sr, rate)
        x = resample_poly(x, rate//g, sr//g)
    return x, sr


def collect(cfg, cache, workers):
    source = Path(cfg['source'])
    speakers = {r[0]:r[2] for line in (source/'speaker-info.txt').read_text().splitlines()[1:]
                if len(r:=line.split())>=3}
    audio_root=source/'wav48_silence_trimmed'
    text_root=source/'txt'
    all_speakers=sorted(set(speakers)|{d.name for d in audio_root.iterdir() if d.is_dir()}|
                        {d.name for d in text_root.iterdir() if d.is_dir()})
    def one(sp):
        sound={p.name.removesuffix('_mic1.flac'):p for p in (audio_root/sp).glob('*_mic1.flac')}
        txt={p.stem:p for p in (text_root/sp).glob('*.txt')}
        stats=dict(mic1=len(sound),transcripts=len(txt),mic1_without_transcript=len(sound.keys()-txt.keys()),
                   transcript_without_mic1=len(txt.keys()-sound.keys()),blank=0,unusable_audio=0)
        utterances={}
        for utt in sorted(sound.keys() & txt.keys()):
            raw=txt[utt].read_text(errors='strict').strip()
            if not normalized(raw):
                stats['blank']+=1
                continue
            samples, sr=load_audio(sound[utt],cfg['sample_rate'])
            if sr!=48000:raise ValueError(f'Unexpected mic1 sample rate {sr}: {utt}')
            if not len(samples) or not np.isfinite(samples).all() or np.max(np.abs(samples))==0:
                stats['unusable_audio']+=1
                continue
            if speakers.get(sp) not in ('M','F'):raise ValueError(f'Missing sex for {sp}')
            np.save(cache/(utt+'.npy'),samples)
            utterances[utt]=dict(speaker=sp,gender=speakers[sp],text=raw,norm=normalized(raw),n=len(samples),
                                 path=str(sound[utt]))
        stats['eligible']=len(utterances)
        return sp,stats,utterances
    catalog={};stats={}
    with ThreadPoolExecutor(workers) as pool:
        for i,(speaker,count,items) in enumerate(pool.map(one,all_speakers),1):
            catalog.update(items);stats[speaker]=count
            if i%10==0 or i==len(all_speakers):
                print(f'indexed {i}/{len(all_speakers)} speakers, {len(catalog)} utterances',flush=True)
    return catalog,stats


def rms(x):
    return float(np.sqrt(np.mean(np.square(x),dtype=np.float64)))


def crop(x,n,rng):
    start=rng.randint(0,len(x)-n)
    return x[start:start+n],start


def csv_file(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)


def generate(cfg, cfg_path, cache, workers, stage):
    dest=Path(cfg['output']).resolve();rate=cfg['sample_rate']
    catalog,counts=collect(cfg,cache,workers)
    by_speaker=defaultdict(list)
    for utt,r in catalog.items():by_speaker[r['speaker']].append(utt)
    speakers=sorted(by_speaker)
    noises=sorted(Path(cfg['noise']).glob('*.wav'))
    if not noises:raise ValueError('WHAM train split is empty')
    rng=random.Random(cfg['seed'])
    # Cover each eligible speaker and sample the remaining targets without replacement.
    targets=[rng.choice(by_speaker[s]) for s in speakers]
    used=set(targets)
    targets+=rng.sample([u for u in sorted(catalog) if u not in used], cfg['mixtures']-len(targets))
    rng.shuffle(targets)
    assert len(set(targets))==cfg['mixtures']
    seeds=[rng.getrandbits(64) for _ in targets]
    split=Path('wav16k/min/train')
    roles=['mix_both','s1','s2','noise','enrollment','interferer_enrollment']
    for role in roles:(stage/split/role).mkdir(parents=True,exist_ok=True)
    meta=stage/'wav16k/min/metadata';meta.mkdir(parents=True,exist_ok=True)
    def array(u):
        return np.load(cache/(u+'.npy'),allow_pickle=False)
    def enroll(utt,rng):
        sp=catalog[utt]['speaker']
        candidates=[u for u in by_speaker[sp] if u!=utt and catalog[u]['norm']!=catalog[utt]['norm']]
        parts=[];segments=[];remain=cfg['enrollment_samples']
        while remain:
            if not candidates:raise ValueError(f'Insufficient independent enrollment for {utt}')
            u=candidates.pop(rng.randrange(len(candidates)))
            a=array(u);n=min(len(a),remain)
            chunk,start=crop(a,n,rng)
            parts.append(chunk);segments.append([u,start,n]);remain-=n
        return np.concatenate(parts),segments
    def build(pair):
        u, seed=pair
        r=random.Random(seed);a=catalog[u];sp1=a['speaker']
        sp2=r.choice([s for s in speakers if s!=sp1])
        v=r.choice([x for x in by_speaker[sp2] if catalog[x]['norm']!=a['norm']])
        b=catalog[v];n=min(a['n'],b['n'])
        x1,off1=crop(array(u),n,r);x2,off2=crop(array(v),n,r)
        noise_path=r.choice(noises)
        noise,noise_sr=load_audio(noise_path,rate)
        reps=math.ceil(n/len(noise))
        if reps>1:noise=np.tile(noise,reps)
        noise,off_noise=crop(noise,n,r)
        sir=r.uniform(*cfg['sir_db']);snr=r.uniform(*cfg['speech_to_noise_db'])
        if min(rms(x1),rms(x2),rms(noise))<=0:raise ValueError(f'Zero RMS in selected crop {u} {v} {noise_path}')
        x1=x1*(cfg['target_rms']/rms(x1));x2=x2*(cfg['target_rms']*10**(-sir/20)/rms(x2))
        speech=x1+x2;noise=noise*(rms(speech)*10**(-snr/20)/rms(noise))
        mix=speech+noise
        gain=min(1.,cfg['peak_ceiling']/max(np.max(np.abs(x)) for x in (mix,x1,x2,noise)))
        ep,e_segs=enroll(u,r);en,e_neg=enroll(v,r)
        # The reader splits mixture_ID on '_'; raw VCTK utterance IDs contain '_'.
        first,second=(t.replace('_','-') for t in (u,v))
        mix_id=first+'_'+second
        for role,wave in zip(roles,(mix*gain,x1*gain,x2*gain,noise*gain,ep,en)):
            sf.write(stage/split/role/(mix_id+'.wav'),wave,rate,subtype='PCM_16')
        return dict(mixture_ID=mix_id,target=u,interferer=v,target_spk=sp1,interferer_spk=sp2,
                    target_gender=a['gender'],interferer_gender=b['gender'],target_text=a['text'],interferer_text=b['text'],
                    length=n,sir_db=sir,snr_db=snr,shared_gain=float(gain),source_offsets=[off1,off2],
                    noise_path=str(noise_path),noise_offset_16k=off_noise,noise_repetitions=reps,noise_native_rate=noise_sr,
                    target_enrollment=e_segs,interferer_enrollment=e_neg)
    records=[]
    with ThreadPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(build,zip(targets,seeds)),1):
            records.append(row)
            if i%500==0:print(f'generated {i}/{len(targets)}',flush=True)
    def wav(r,role):return str(dest/split/role/(r['mixture_ID']+'.wav'))
    csv_file(meta/'mixture_train_mix_both.csv',['mixture_ID','mixture_path','source_1_path','source_2_path','noise_path','length'],
             ([r['mixture_ID'],*(wav(r,role) for role in roles[:4]),r['length']] for r in records))
    csv_file(meta/'metrics_train_mix_both.csv',['mixture_ID','source_1_SNR','source_2_SNR','noise_SNR'],
             ([r['mixture_ID'],r['sir_db'],-r['sir_db'],r['snr_db']] for r in records))
    csv_file(stage/split/'mixture2enrollment.csv',['mixture_id','utterance_id','enr_path1','length1'],
             ([r['mixture_ID'],r['target'].replace('_','-'),wav(r,'enrollment'),cfg['enrollment_samples']] for r in records))
    for name,rows in [('pairs',records),('utterances',(dict(id=k,**v) for k,v in sorted(catalog.items())))]:
        with (meta/(name+'.jsonl')).open('w') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (meta/'speakers.json').write_text(json.dumps(counts,indent=2)+'\n')
    shutil.copyfile(cfg_path,stage/'generation.json')
    shutil.copyfile(__file__,stage/'generate_vctk_rl.py')
    (stage/'GENERATED.json').write_text(json.dumps(dict(mixtures=len(records),seed=cfg['seed'],speakers=len(speakers)))+'\n')
    if dest.exists():raise FileExistsError(dest)
    stage.rename(dest)


def main():
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--workers',type=int,default=16)
    args=p.parse_args();cfg=json.loads(args.config.read_text());dest=Path(cfg['output']).resolve()
    stage=dest.with_name('.'+dest.name+'.building')
    if dest.exists():raise FileExistsError(dest)
    stage.mkdir(parents=True,exist_ok=True)
    with (stage/'.writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix='vctk-rl-mic1-') as tmp:
            generate(cfg,args.config,Path(tmp),args.workers,stage)
    print(f'published {dest}',flush=True)

if __name__=='__main__':main()
