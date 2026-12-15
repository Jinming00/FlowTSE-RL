from contextlib import nullcontext
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import torch
from flowtse_rl.rl_nisqa import NISQAReward
from flowtse_rl.rl_training import reward_names
from train_rl_alternatives import advantageflow_update, select_valid_groups


class VctkRewardsTest(TestCase):
    def test_channel_order_and_fifth_nisqa_is_opt_in(self):
        cfg = dict(enrollment_reward=False, asr={'reference':'clean_crop_asr'}, speaker_contrast=True, nisqa={'batch_size':4})
        self.assertEqual(reward_names(cfg), ('dnsmos_ovrl','pesq','wer_reward','speaker_contrast','nisqa'))
        self.assertEqual(reward_names({}), ('dnsmos_ovrl','pesq','enrollment_similarity'))
        reference = dict(enrollment_reward=False, asr={'reference':'clean_crop_asr'}, speaker_contrast=True, estoi=True)
        self.assertEqual(reward_names(reference), ('dnsmos_ovrl','pesq','wer_reward','speaker_contrast','estoi'))
        self.assertEqual(reward_names(dict(cfg, estoi=True))[-2:], ('nisqa','estoi'))

    def test_nisqa_selects_overall_mos_in_order_across_padded_minibatches(self):
        scorer = NISQAReward.__new__(NISQAReward)
        scorer.device, scorer.batch_size = 'cpu', 2
        scorer.features = lambda wave, rate: wave[:,None]
        scorer.model = lambda values, lengths: torch.stack((values.sum(dim=(1,2))/lengths, lengths+10),dim=1)
        self.assertEqual(scorer.score([torch.tensor([1.,3.]),torch.tensor([5.]),torch.tensor([4.])],24000),[2.,5.,4.])

    def test_all_tied_groups_leave_no_examples(self):
        cfg = {'rl':{'group_size':8,'prompts_per_batch':2},'reward':{}}
        data = torch.ones(16,2,2)
        rows = [dict.fromkeys(reward_names({}), 1.) for _ in data]
        empty,_,rewards,report = select_valid_groups(data,(data,),rows,cfg,torch.ones(3),torch.ones(3),[0,1],42,allow_empty=True)
        self.assertEqual((len(empty),len(rewards),report['valid_groups']),(0,0,0))

    def test_af_rollout_diagnostics_use_actual_clipped_advantage(self):
        cfg = {'rl': {'group_size':2,'prompts_per_batch':3}, 'reward':{},
               'alternative':{'method':'advantageflow','margin':.1}}
        data=torch.ones(6,2,2)
        rows=[dict.fromkeys(reward_names({}),v) for v in (0.,2.,1.,1.,float('nan'),1.)]
        diag={}
        a,_,r,rep=select_valid_groups(data,(data,),rows,cfg,torch.ones(3),torch.ones(3),[0,1,2],42,
            allow_empty=True,diagnostic_totals=diag)
        self.assertEqual(len(a),2)
        self.assertEqual((diag['valid_groups'],diag['tied_groups'],diag['invalid_groups']),(1,1,1))
        self.assertEqual(diag['clipped_advantages'],2)
        self.assertEqual(diag['advantage_sq_sum'],2.)
        self.assertEqual(diag['combined_within_std_sum'],3.)
        self.assertEqual(diag['component_std_over_scale_sum'],[1.,1.,1.])

    def test_microbatch_matches_full_gradient_and_reference_is_frozen(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(.7))
            def forward(self,x,*args):
                return x*self.weight
        model=Policy()
        old=deepcopy(model).requires_grad_(False)
        ref=deepcopy(model).requires_grad_(False)
        ref.weight.fill_(.3)
        target=torch.randn(5,2,4)
        lengths=torch.ones(5,dtype=torch.long)*4
        cond=(target,target,lengths,lengths)
        adv=torch.linspace(-1,1,5)
        results=[]
        with patch('train_rl_alternatives.autocast',side_effect=nullcontext):
            for width in (None,2):
                policy=deepcopy(model)
                opt=torch.optim.SGD(policy.parameters(),lr=.1)
                torch.manual_seed(42)
                loss,norm=advantageflow_update(policy,old,target,cond,adv,torch.ones(5),.1,opt,
                    list(policy.parameters()),1.,reference_model=ref,candidate_microbatch=width)
                results.append(torch.tensor([loss,norm,policy.weight.detach()]))
        torch.testing.assert_close(*results)
        self.assertIsNone(ref.weight.grad)
