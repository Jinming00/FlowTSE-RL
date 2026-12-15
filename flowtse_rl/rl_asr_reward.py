"""Crop-aligned ASR consistency reward, distinct from true-text DEV WER."""
from pathlib import Path

import numpy as np
import torch

from .scoring.asr import configure_audio_only_transformers, normalize_text


def normalize_crop_transcript(text):
    value=normalize_text(text)
    return value if any(character.isalnum() for character in value) else ''


def score_transcripts(reference, hypothesis):
    """Keep uncapped WER for diagnostics and bound its reward to [0, 1]."""
    from jiwer import wer

    reference, hypothesis = normalize_crop_transcript(reference), normalize_crop_transcript(hypothesis)
    if not reference:
        return dict(wer_proxy=None, wer_reward=None, error='Empty clean-crop ASR reference')
    value = float(wer(reference, hypothesis))
    if not np.isfinite(value):
        raise ValueError('Non-finite crop WER')
    return dict(wer_proxy=value, wer_reward=1.0-min(value, 1.0))


class CropASRReward:
    """Resident Qwen; transcribe each unique clean crop once per request."""

    def __init__(self, model_path, device='cuda', batch_size=8, max_new_tokens=128,
                 language='English'):
        path = Path(model_path).resolve()
        if not (path/'config.json').is_file():
            raise FileNotFoundError('Missing local reward ASR model: '+str(path))
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError('ASR batch size and token limit must be positive')
        configure_audio_only_transformers()
        from qwen_asr import Qwen3ASRModel
        self.model = Qwen3ASRModel.from_pretrained(str(path), local_files_only=True,
            dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
            device_map='cuda:0' if device == 'cuda' else 'cpu',
            max_inference_batch_size=batch_size, max_new_tokens=max_new_tokens)
        self.model.model.eval().requires_grad_(False)
        self.batch_size, self.language = batch_size, language

    @torch.inference_mode()
    def transcribe(self, waves):
        result = []
        for start in range(0, len(waves), self.batch_size):
            batch = waves[start:start+self.batch_size]
            audio = [(np.asarray(wave, dtype=np.float32), 16000) for wave in batch]
            outputs = self.model.transcribe(audio=audio, language=[self.language]*len(batch))
            if isinstance(outputs, (str, dict)) or hasattr(outputs, 'text'):
                outputs = [outputs]
            if len(outputs) != len(batch):
                raise RuntimeError('Incomplete ASR reward transcription coverage')
            for output in outputs:
                text = (output if isinstance(output, str) else
                        output.get('text', output.get('transcription', '')) if isinstance(output, dict)
                        else output.text)
                result.append(normalize_crop_transcript(text))
        return result

    def score(self, predictions, targets):
        if len(predictions) != len(targets):
            raise ValueError('Prediction/reference crop counts differ')
        unique, mapping, positions = [], {}, []
        for target in targets:
            value = np.asarray(target, dtype=np.float32)
            key = value.tobytes()
            if key not in mapping:
                mapping[key] = len(unique)
                unique.append(value)
            positions.append(mapping[key])
        references = self.transcribe(unique)
        hypotheses = self.transcribe(predictions)
        if len(hypotheses) != len(predictions) or len(references) != len(unique):
            raise RuntimeError('Incomplete ASR reference/hypothesis coverage')
        return [dict(score_transcripts(references[position], hypothesis),
                     wer_reference_text=references[position], wer_hypothesis=hypothesis,
                     wer_reference_source='clean_crop_asr')
                for position, hypothesis in zip(positions, hypotheses)]
