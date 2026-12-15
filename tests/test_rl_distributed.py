"""Small controls for global valid-group weighting and masked LoRA gradients."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_baseline import tiny_model
from flowtse_rl.rl import inject_lora,sample_window_sde,grpo_loss
from flowtse_rl.rl_distributed import (make_learning_rate, restore_checkpoint, reward_groups,
                                      save_checkpoint, signature, valid_weights)
from flowtse_rl.rl_training import reward_names,combine_rewards


class DistributedMathTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)

    def test_optional_wer_component_preserves_legacy_order_and_masks_invalid_references(self):
        original=('dnsmos_ovrl','pesq','enrollment_similarity')
        self.assertEqual(reward_names({}),original)
        names=reward_names({'asr':{'reference':'clean_crop_asr'}})
        self.assertEqual(names,original+('wer_reward',))
        rows=[dict(dnsmos_ovrl=3.,pesq=2.,enrollment_similarity=.8,wer_reward=.5) for _ in range(4)]
        rows[1]['wer_reward']=None
        raw,finite=reward_groups(rows,2,2,torch.device('cpu'),names)
        self.assertEqual(raw.shape,(4,4))
        self.assertEqual(finite.tolist(),[False,True])
        values=combine_rewards(raw,torch.ones(4),torch.ones(4))
        self.assertAlmostEqual(float(values[-1]),6.3,places=5)
        with self.assertRaises(ValueError):reward_names({'asr':{'reference':'whole_utterance_text'}})

    def test_invalid_candidate_excludes_its_whole_prompt(self):
        rows=[dict(dnsmos_ovrl=3.,pesq=2.,enrollment_similarity=.8) for _ in range(8)]
        rows[2]['pesq']=None
        raw,finite=reward_groups(rows,2,4,torch.device('cpu'))
        self.assertEqual(finite.tolist(),[False,True])
        self.assertTrue(torch.isfinite(raw).all())
        weights,count,scale=valid_weights(finite,4,1)
        self.assertEqual(weights.tolist(),[0.,0.,0.,0.,1.,1.,1.,1.])
        self.assertEqual(float(count),4.);self.assertEqual(scale,2.)

    def test_masked_loss_matches_the_eligible_group_alone(self):
        model=tiny_model().eval();inject_lora(model,4,8)
        mixture,enrollment=torch.randn(4,4,9),torch.randn(4,4,5)
        lengths,elengths=torch.full((4,),9),torch.full((4,),5)
        _,records=sample_window_sde(model,mixture,enrollment,lengths,elengths,steps=4,window_size=1)
        advantages=torch.tensor([1.,-1.,.5,-.5])
        loss,_=grpo_loss(model,records,advantages,mixture,enrollment,lengths,elengths,
                          sample_weights=torch.tensor([0.,0.,1.,1.]),loss_scale=2.)
        loss.backward()
        masked={n:p.grad.clone() for n,p in model.named_parameters() if p.requires_grad}
        model.zero_grad(set_to_none=True)
        from flowtse_rl.rl import Transition
        part=[Transition(r.state[2:],r.action[2:],r.time[2:],r.dt,r.old_log_density[2:]) for r in records]
        control,_=grpo_loss(model,part,advantages[2:],mixture[2:],enrollment[2:],lengths[2:],elengths[2:])
        control.backward()
        for name,p in model.named_parameters():
            if p.requires_grad:torch.testing.assert_close(p.grad,masked[name],atol=1e-8,rtol=1e-4)


class LearningRateTests(unittest.TestCase):
    def test_cosine_resume_uses_saved_update_and_fixed_horizon(self):
        settings = dict(seed=42, checkpoint='sft.ckpt', distributed={'gpus': 1},
                        reward={}, validation={}, rl=dict(max_updates=5, learning_rate=1e-5,
                            lr_schedule=dict(type='cosine', minimum_lr=1e-6, decay_updates=5)))
        rate = make_learning_rate(settings['rl'])
        self.assertAlmostEqual(rate(0), 1e-5)
        self.assertAlmostEqual(rate(2), 5.5e-6)
        self.assertEqual(rate(4), 1e-6)
        self.assertEqual(rate(5), 1e-6)
        self.assertEqual(make_learning_rate({'learning_rate': 1e-5})(7500), 1e-5)

        model = torch.nn.Module()
        model.lora_a = torch.nn.Parameter(torch.tensor([1.0]))
        system = SimpleNamespace(model=model, config={})
        accelerator = SimpleNamespace(is_main_process=True, num_processes=1,
            process_index=0, device=torch.device('cpu'), wait_for_everyone=lambda: None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate(0))
        model.lora_a.grad = torch.ones_like(model.lora_a)
        optimizer.step()
        progress = dict(updates=1, checkpoint_generation=0, prompts_seen=16, train_items=100)

        with TemporaryDirectory() as directory, patch('flowtse_rl.rl_distributed.local_rng', return_value={}), \
                patch('flowtse_rl.rl_distributed.set_local_rng'):
            output = Path(directory)
            save_checkpoint(system, optimizer, progress, torch.ones(4), settings, output, accelerator)

            for update in range(1, 5):
                optimizer.param_groups[0]['lr'] = rate(update)
                optimizer.step()
            uninterrupted = model.lora_a.detach().clone()

            extended = deepcopy(settings)
            extended['rl']['max_updates'] = 8
            self.assertEqual(signature(extended), signature(settings))
            restored_optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            restored, _ = restore_checkpoint(system, restored_optimizer, extended, output, accelerator)
            self.assertEqual(restored['updates'], 1)
            resumed_rate = make_learning_rate(extended['rl'])
            for update in range(restored['updates'], 5):
                restored_optimizer.param_groups[0]['lr'] = resumed_rate(update)
                restored_optimizer.step()
            torch.testing.assert_close(model.lora_a, uninterrupted, rtol=0, atol=0)

            extended['rl']['lr_schedule']['decay_updates'] = 8
            with self.assertRaisesRegex(ValueError, 'resume signature'):
                restore_checkpoint(system, restored_optimizer, extended, output, accelerator)


if __name__=='__main__':unittest.main()
