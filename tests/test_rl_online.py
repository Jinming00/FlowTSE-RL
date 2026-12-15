from copy import deepcopy
import unittest
import torch
from flowtse_rl.rl import grpo_loss,sample_window_sde,group_advantages
from flowtse_rl.rl_online import record_dispersion, regression_weights, regression_update

class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.coeff=torch.nn.Parameter(torch.tensor(.6))
    def forward(self,x,*args):return x*self.coeff

class OnlineTests(unittest.TestCase):
    def test_full_grpo_requires_frozen_teacher_and_replay_matches(self):
        m=Policy()
        ref=deepcopy(m).requires_grad_(False)
        obs=torch.randn(4,3,5);lengths=torch.full((4,),5)
        args=(obs,obs,lengths,lengths)
        _,tr=sample_window_sde(m,*args,steps=4,start_step=1,window_size=1)
        a=torch.tensor([-1.,1.,-1.,1.])
        with self.assertRaises(ValueError):grpo_loss(m,tr,a,*args)
        with self.assertRaises(ValueError):grpo_loss(m,tr,a,*args,reference_model=m)
        loss,stats=grpo_loss(m,tr,a,*args,reference_model=ref)
        self.assertEqual(float(stats['log_ratio_abs_max']),0.)
        self.assertEqual(float(stats['reference_kl']),0.)
        loss.backward()
        self.assertTrue(torch.isfinite(m.coeff.grad))
        self.assertIsNone(ref.coeff.grad)

    def test_dispersion_keeps_ties_separate_from_invalid(self):
        scores=torch.tensor([[1.,3.],[1.,1.],[0.,0.]])
        finite=torch.tensor([True,True,False])
        valid=torch.tensor([True,False,False])
        advantages,_=group_advantages(scores)
        metrics={}
        for _ in range(2):
            record_dispersion(metrics,scores.flatten()[:,None],finite,valid,scores,advantages,torch.tensor([2.]))
        self.assertEqual(metrics['drawn_groups'],6)
        self.assertEqual(metrics['tied_groups'],2)
        self.assertEqual(metrics['invalid_groups'],2)
        self.assertEqual(metrics['valid_groups'],2)
        self.assertEqual(metrics['component_std_over_scale_sum'],[1.])
        self.assertEqual(sum(metrics['advantage_histogram']),4)
        self.assertEqual(metrics['advantage_sq_sum'],4)


class RolloutOptionTests(unittest.TestCase):
    def test_shared_initial_noise_is_per_group(self):
        m=Policy()
        obs=torch.randn(2,3,5).repeat_interleave(2,0);lengths=torch.full((4,),5)
        args=(obs,obs,lengths,lengths)
        torch.manual_seed(0)
        _,tr=sample_window_sde(m,*args,steps=4,start_step=1,window_size=1,shared_noise_group=2)
        s=tr[0].state
        torch.testing.assert_close(s[0],s[1]);torch.testing.assert_close(s[2],s[3])
        self.assertFalse(torch.allclose(s[0],s[2]))
        self.assertFalse(torch.allclose(tr[0].action[0],tr[0].action[1]))
        torch.manual_seed(0)
        _,tr=sample_window_sde(m,*args,steps=4,start_step=1,window_size=1)
        self.assertFalse(torch.allclose(tr[0].state[0],tr[0].state[1]))
        with self.assertRaises(ValueError):
            sample_window_sde(m,*args,steps=4,start_step=1,window_size=1,shared_noise_group=3)

    def test_multiple_dpo_pairs_per_group(self):
        from train_rl_alternatives import select_pairs
        rewards=torch.tensor([[.1,.9,.5,.3],[.4,.2,.8,.6]])
        target=torch.arange(8.)[:,None,None];cond=(torch.arange(8.),)
        one=select_pairs(target,cond,rewards,{})
        self.assertEqual(one['target'].flatten().tolist(),[1.,0.,6.,5.])
        two=select_pairs(target,cond,rewards,{},2)
        self.assertEqual(two['target'].flatten().tolist(),[1.,0.,2.,3.,6.,5.,7.,4.])
        self.assertEqual(two['conditions'][0].tolist(),[1.,0.,2.,3.,6.,5.,7.,4.])
        self.assertEqual([round(g,6) for g in two['reward_gap']],[.8,.2,.6,.2])
        with self.assertRaises(ValueError):select_pairs(target,cond,rewards,{},3)


class Velocity(torch.nn.Module):
    """model(state, time, enrollment, mixture, lengths, elengths) -> velocity."""
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(.5))
    def forward(self, state, time, enrollment, mixture, lengths, elengths):
        return self.scale * (mixture - state)


class RegressionTests(unittest.TestCase):
    def test_weights(self):
        scores = torch.tensor([[1., 3., 2.], [5., 5., 5.], [0., -1., 4.]])
        valid = torch.tensor([True, False, True])
        best = regression_weights('best_of_n', scores, valid)
        self.assertTrue(torch.equal(best, torch.tensor([[0., 1., 0.], [0., 0., 0.], [0., 0., 1.]])))
        soft = regression_weights('reward_weighted', scores, valid)
        self.assertTrue(torch.allclose(soft.sum(1), torch.tensor([1., 0., 1.])))
        self.assertTrue(bool(soft[0, 1] > soft[0, 2] > soft[0, 0]))
        sharp = regression_weights('reward_weighted', scores, valid, temperature=1e-3)
        self.assertTrue(torch.allclose(sharp, best, atol=1e-6))
        with self.assertRaises(ValueError):
            regression_weights('reward_weighted', scores, valid, temperature=0.)

    def test_update_moves_policy_and_checks_initial_anchor(self):
        torch.manual_seed(0)
        model = Velocity()
        reference = deepcopy(model).requires_grad_(False)
        frames = torch.full((4,), 6)
        conditions = (torch.randn(4, 3, 6), torch.randn(4, 3, 6), frames, frames)
        target = torch.randn(4, 3, 6)
        weight = torch.tensor([1., 0., 0., 1.])
        settings = dict(rl=dict(gradient_clip=1.), alternative=dict(candidate_microbatch=2, reference_weight=.1))
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        before = float(model.scale)
        loss, norm, stats = regression_update(model, reference, target, conditions, weight, optimizer,
                                              list(model.parameters()), settings, initial=True)
        self.assertTrue(torch.isfinite(loss) and norm > 0)
        self.assertEqual(stats['regression_items'], 2)
        self.assertEqual(stats['anchor_mse'], 0.)
        self.assertNotEqual(float(model.scale), before)
        self.assertIsNone(reference.scale.grad)
        with self.assertRaises(RuntimeError):
            regression_update(model, reference, target, conditions, weight, optimizer,
                              list(model.parameters()), settings, initial=True)
