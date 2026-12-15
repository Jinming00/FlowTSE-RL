"""ASR reward direction, crop reference reuse and empty-text behavior."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from flowtse_rl.rl_asr_reward import CropASRReward, score_transcripts


@unittest.skipUnless(find_spec('jiwer') and find_spec('whisper_normalizer'), 'Run in scoring environment')
class ASRRewardTests(unittest.TestCase):
    def test_word_errors_decrease_reward_and_empty_prediction_is_penalized(self):
        perfect=score_transcripts('HELLO, WORLD!', 'hello world')
        partial=score_transcripts('hello world', 'hello')
        empty=score_transcripts('hello world', '')
        self.assertEqual([perfect['wer_proxy'],partial['wer_proxy'],empty['wer_proxy']],[0.,.5,1.])
        self.assertEqual([perfect['wer_reward'],partial['wer_reward'],empty['wer_reward']],[1.,.5,0.])

    def test_insertions_remain_visible_after_reward_is_bounded(self):
        value=score_transcripts('hello', 'hello world alpha beta gamma')
        self.assertEqual(value['wer_proxy'],4.)
        self.assertEqual(value['wer_reward'],0.)

    def test_empty_clean_reference_is_invalid_rather_than_a_free_reward(self):
        value=score_transcripts('...', 'hallucinated words')
        self.assertIsNone(value['wer_reward'])
        self.assertIn('error',value)

    def test_each_shared_clean_crop_is_transcribed_once(self):
        worker=CropASRReward.__new__(CropASRReward);calls=[]
        clean_a=np.arange(12,dtype=np.float32);clean_b=np.arange(12,dtype=np.float32)+1
        def transcribe(waves):
            calls.append([np.array(wave,copy=True) for wave in waves])
            return ['hello world','alpha beta'] if len(calls)==1 else ['hello world','hello','alpha','']
        worker.transcribe=transcribe
        rows=worker.score([np.zeros(12,dtype=np.float32)]*4,[clean_a,clean_a.copy(),clean_b,clean_b.copy()])
        self.assertEqual([len(batch) for batch in calls],[2,4])
        np.testing.assert_array_equal(calls[0][0],clean_a)
        np.testing.assert_array_equal(calls[0][1],clean_b)
        self.assertEqual([row['wer_proxy'] for row in rows],[0.,.5,.5,1.])
        self.assertEqual([row['wer_reference_text'] for row in rows],['hello world']*2+['alpha beta']*2)
        self.assertTrue(all(row['wer_reference_source']=='clean_crop_asr' for row in rows))

    def test_invalid_waveforms_do_not_poison_the_asr_batch(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import Mock
        from flowtse_rl.rl_rewards import RewardBackend
        worker=RewardBackend.__new__(RewardBackend)
        worker.names=('dnsmos_ovrl','pesq','enrollment_similarity','wer_reward')
        worker.asr=Mock();worker.asr.score.side_effect=AssertionError('Invalid waves reached ASR')
        worker.embedding=lambda wave:np.array([1.,0.])
        with ThreadPoolExecutor(max_workers=1) as pool,tempfile.TemporaryDirectory() as temp:
            worker.pool=pool;path=Path(temp)/'arrays.npz'
            np.savez(path,sample_rate=16000,prediction=np.full((2,48000),np.nan,dtype=np.float32),
                     target=np.zeros((2,48000),dtype=np.float32),enrollment=np.ones((2,48000),dtype=np.float32),
                     prediction_lengths=[48000]*2,target_lengths=[48000]*2,enrollment_lengths=[48000]*2)
            rows=worker.score({'arrays':str(path)})
        worker.asr.score.assert_not_called()
        self.assertTrue(all(row['wer_reward'] is None and 'error' in row for row in rows))


if __name__=='__main__':unittest.main()
