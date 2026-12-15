import unittest

import torch

from flowtse_rl.data import collate_mixtures
from flowtse_rl.rl_speaker_contrast import summarize
from flowtse_rl.rl_training import REWARD_NAMES, reward_names, reward_references


def item(length, interferer=True):
    value = dict(mixture=torch.randn(length), target=torch.randn(length), enrollment=torch.randn(5))
    if interferer:
        value['interferer'] = torch.randn(length)
    return value


class SpeakerContrastTests(unittest.TestCase):
    def test_reward_order_matches_backend(self):
        self.assertEqual(reward_names({}), REWARD_NAMES)
        self.assertEqual(reward_names({'speaker_contrast': True})[-1], 'speaker_contrast')
        asr = {'reference': 'clean_crop_asr'}
        self.assertEqual(reward_names({'asr': asr, 'speaker_contrast': True})[-2:],
                         ('wer_reward', 'speaker_contrast'))

    def test_collate_pads_interferer_like_mixture(self):
        batch = collate_mixtures([item(7), item(4)])
        self.assertEqual(batch['interferer'].shape, batch['mixture'].shape)
        self.assertTrue(torch.equal(batch['interferer_lengths'], batch['mixture_lengths']))
        self.assertEqual([len(x) for x in reward_references(batch)['interferers']], [7, 4])

    def test_collate_without_interferer_is_unchanged(self):
        batch = collate_mixtures([item(7, False), item(4, False)])
        self.assertNotIn('interferer', batch)
        self.assertEqual(reward_references(batch), {})
        with self.assertRaises(RuntimeError):
            collate_mixtures([item(7), item(4, False)])

    def test_summary_counts_confusion_and_mixed_groups(self):
        rows = []
        for slot, values in enumerate([(0.5, 0.4), (-0.2, 0.3), (-0.1, -0.3)]):
            for value in values:
                rows.append(dict(batch=0, slot=slot, speaker_contrast=value,
                                 target_similarity=0.5, interferer_similarity=0.5 - value))
        rows.append(dict(batch=0, slot=3, speaker_contrast=None, error='bad'))
        summary = summarize(rows, 2)
        self.assertEqual(summary['valid'], 6)
        self.assertAlmostEqual(summary['confused_fraction'], 3 / 6)
        self.assertAlmostEqual(summary['mixed_sign_group_fraction'], 1 / 3)
        self.assertAlmostEqual(summary['all_confused_group_fraction'], 1 / 3)


if __name__ == '__main__':
    unittest.main()
