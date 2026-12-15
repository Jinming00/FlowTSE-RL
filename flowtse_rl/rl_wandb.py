"""Optional RL logging."""
from copy import deepcopy


def run_config(settings,base):
    """Report the RL recipe instead of inheriting SFT optimizer/batch settings."""
    config=deepcopy(settings)
    config['checkpoint']=dict(dir=settings['output_dir'],resume=None,
                              initialization=settings['checkpoint'])
    config['train']['wandb_sync_prior_offline']=False
    for name in ('model','audio','flow'):
        config[name]=deepcopy(base[name])
    config['flow']['steps']=settings['rl']['steps']
    config['optimizer']=dict(name='AdamW',lr=settings['rl']['learning_rate'],
                             betas=[.9,.999],weight_decay=0.,schedule='constant')
    schedule = settings['rl'].get('lr_schedule')
    if schedule is not None:
        config['optimizer'].update(schedule=schedule['type'], minimum_lr=schedule['minimum_lr'],
                                   decay_updates=schedule['decay_updates'])
    config['data']={key:deepcopy(value) for key,value in base['data'].items()
                    if key not in {'max_frames_per_batch','max_samples_per_batch','num_workers',
                                   'validation_batch_size','validation_segment_seconds'}}
    return config
