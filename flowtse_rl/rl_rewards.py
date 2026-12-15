"""Persistent local reward worker, run in the existing metrics environment.

Array IPC avoids quantizing generated speech or restarting reward models each
iteration. No downloads. DNSMOS OVRL follows Microsoft's non-personalized
calibration and the production short-audio repetition/window protocol.
Speaker reward compares generated speech with enrollment, not clean target.
The optional speaker-contrast reward is cos(output, clean target) minus
cos(output, clean interferer) on the same TRAIN crop.
The optional ESTOI reward is intrusive extended STOI against the clean target crop
and is appended after NISQA.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from torchaudio.compliance.kaldi import fbank


NAMES = ("dnsmos_ovrl", "pesq", "enrollment_similarity")


class RewardBackend:
    speaker_batch_size = 1
    speaker_contrast = False

    def __init__(self, dns_model, speaker_model, device="cpu", workers=4, asr_model=None,
                 asr_batch_size=8, asr_max_new_tokens=128, asr_language='English',
                 speaker_batch_size=1, speaker_contrast=False, enrollment_reward=True, nisqa_root=None,
                 nisqa_batch_size=4, nisqa_optional_packages=None, estoi_reward=False):
        torch.set_num_threads(1)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        if speaker_batch_size < 1:
            raise ValueError("Speaker inference batch size must be positive")
        self.speaker_batch_size = speaker_batch_size
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("Reward CUDA provider unavailable")
            providers = [("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0,
                         "cudnn_conv_algo_search": "HEURISTIC", "gpu_mem_limit": 2 << 30})]
        self.dns = ort.InferenceSession(str(dns_model), sess_options=options, providers=providers)
        self.speaker = ort.InferenceSession(str(speaker_model), sess_options=options, providers=providers)
        expected = "CUDAExecutionProvider" if device == "cuda" else "CPUExecutionProvider"
        for session in (self.dns, self.speaker):
            if session.get_providers()[0] != expected:
                raise RuntimeError("Reward provider silently fell back")
            session.disable_fallback()
        self.asr = None
        self.enrollment_reward = enrollment_reward
        self.names = NAMES if enrollment_reward else NAMES[:2]
        if asr_model:
            from .rl_asr_reward import CropASRReward
            self.asr = CropASRReward(asr_model, device=device, batch_size=asr_batch_size,
                                     max_new_tokens=asr_max_new_tokens, language=asr_language)
            self.names += ('wer_reward',)
        # Appended after the ASR reward; rl_training.reward_names uses the same order.
        self.speaker_contrast = bool(speaker_contrast)
        if self.speaker_contrast:
            self.names += ('speaker_contrast',)
        self.nisqa = None
        if nisqa_root:
            from .rl_nisqa import NISQAReward
            self.nisqa = NISQAReward(nisqa_root, device, nisqa_batch_size, nisqa_optional_packages)
            self.names += ('nisqa',)
        # Appended last; rl_training.reward_names uses the same order.
        self.estoi_reward = bool(estoi_reward)
        if self.estoi_reward:
            self.names += ('estoi',)

    def dns_score(self, wave):
        samples = 144160
        audio = wave.numpy()
        while len(audio) < samples:
            audio = np.concatenate((audio, audio))
        values = []
        for index in range(int(np.floor(len(audio) / 16000) - 9.01) + 1):
            segment = audio[index * 16000:index * 16000 + samples][None].astype(np.float32)
            raw = float(self.dns.run(None, {"input_1": segment})[0][0][2])
            values.append(-0.06766283 * raw * raw + 1.11546468 * raw + 0.04602535)
        return float(np.mean(values))

    @staticmethod
    def speaker_features(wave):
        features = fbank(wave[None], num_mel_bins=80, frame_length=25, frame_shift=10,
                         sample_frequency=16000, window_type="hamming", dither=0., use_energy=False)
        return (features - features.mean(0)).numpy()

    def embeddings(self, waves):
        by_length = defaultdict(list)
        output = [None] * len(waves)
        for index, wave in enumerate(waves):
            try:
                features = self.speaker_features(wave)
            except ValueError:
                continue
            by_length[len(features)].append((index, features))
        for records in by_length.values():
            for offset in range(0, len(records), self.speaker_batch_size):
                batch = records[offset:offset + self.speaker_batch_size]
                results = self.speaker.run(["embs"], {"feats": np.stack([features for _, features in batch])})[0]
                for (index, _), result in zip(batch, results):
                    result = result.astype(np.float64)
                    norm = np.linalg.norm(result)
                    if np.isfinite(norm) and norm > 0:
                        output[index] = result / norm
        return output

    def unique_embeddings(self, unique):
        """Embed each distinct waveform once; failures map to None."""
        if self.speaker_batch_size > 1:
            return dict(zip(unique, self.embeddings(list(unique.values()))))
        result = {}
        for key, wave in unique.items():
            try:
                result[key] = self.embedding(wave)
            except ValueError:
                result[key] = None
        return result

    def embedding(self, wave):
        result = self.embeddings([wave])[0]
        if result is None:
            raise ValueError("Invalid speaker embedding")
        return result

    def enrollment_margins(self, request):
        """WeSpeaker cosine difference using only prediction and two independent enrollments."""
        keys = {}
        unique = {}
        with np.load(request['arrays'], allow_pickle=False) as data:
            rate = int(data['sample_rate'])
            for role in ('prediction', 'positive', 'negative'):
                keys[role] = []
                for row, length in zip(data[role], data[role+'_lengths']):
                    wave = torchaudio.functional.resample(torch.from_numpy(row[:int(length)].copy()), rate, 16000)
                    key = wave.numpy().tobytes()
                    unique[key] = wave
                    keys[role].append(key)
        if len({len(v) for v in keys.values()}) != 1:
            raise ValueError('Mismatched registration probe lengths')
        vectors = self.unique_embeddings(unique)
        rows = []
        for a,b,c in zip(keys['prediction'],keys['positive'],keys['negative']):
            if any(vectors[k] is None for k in (a,b,c)):
                rows.append(dict(enrollment_contrast=None, registration_error='Invalid embedding'))
                continue
            pos,neg = (float(np.clip(vectors[a] @ vectors[k],-1,1)) for k in (b,c))
            rows.append(dict(enrollment_contrast=pos-neg, target_enrollment_cos=pos, interferer_enrollment_cos=neg))
        return rows

    def score(self, request):
        from pesq import pesq
        from pystoi import stoi
        with np.load(request["arrays"], allow_pickle=False) as data:
            rate = int(data["sample_rate"])
            original = {key: [torch.from_numpy(row[:int(n)].copy())
                              for row, n in zip(data[key], data[key + "_lengths"])]
                        for key in ("prediction", "target")}
            waves = {key: [torchaudio.functional.resample(torch.from_numpy(row[:int(n)].copy()), rate, 16000)
                          for row, n in zip(data[key], data[key + "_lengths"])]
                     for key in ("prediction", "target", "enrollment", "interferer") if key in data.files}
        if self.speaker_contrast and "interferer" not in waves:
            raise ValueError("Speaker-contrast reward requires interferer waveforms")
        count = len(waves["prediction"])
        if any(len(value) != count for value in waves.values()):
            raise ValueError("Reward inputs have different row counts")
        # Deduplicate repeated enrollment arrays within each candidate group.
        enrollment_keys = [wave.numpy().tobytes() for wave in waves["enrollment"]]
        unique = dict(zip(enrollment_keys, waves["enrollment"]))
        use_enrollment = getattr(self, 'enrollment_reward', True)
        enrollment_embeddings = self.unique_embeddings(unique) if use_enrollment else {}
        contrast_keys = contrast_embeddings = None
        if self.speaker_contrast:
            # A group shares one target/interferer crop, so embed each once.
            contrast_keys = {name: [wave.numpy().tobytes() for wave in waves[name]]
                             for name in ("target", "interferer")}
            references = {}
            for name in ("target", "interferer"):
                references.update(zip(contrast_keys[name], waves[name]))
            contrast_embeddings = self.unique_embeddings(references)

        def quality(index):
            pred, target = waves["prediction"][index], waves["target"][index]
            if len(pred) != len(target) or not torch.isfinite(pred).all() or pred.abs().max() <= 1e-8:
                raise ValueError("Invalid or mismatched reward waveforms")
            metrics = dict(pesq=float(pesq(16000, target.numpy(), pred.numpy(), "wb")))
            if request.get("core", False):
                x, y = original["prediction"][index].double(), original["target"][index].double()
                x, y = x - x.mean(), y - y.mean()
                projection = (x @ y) * y / y.square().sum().clamp_min(1e-8)
                metrics["si_sdr"] = float(10 * torch.log10(projection.square().sum().clamp_min(1e-8) /
                                                          (x - projection).square().sum().clamp_min(1e-8)))
                metrics["estoi"] = float(stoi(target.numpy(), pred.numpy(), 16000, extended=True))
            elif getattr(self, "estoi_reward", False):
                metrics["estoi"] = float(stoi(target.numpy(), pred.numpy(), 16000, extended=True))
            return metrics

        def safe_quality(index):
            try:
                return quality(index)
            except Exception as error:
                return {'error': f'{type(error).__name__}: {error}'}
        quality_rows = list(self.pool.map(safe_quality, range(count)))
        asr_rows = None
        if self.asr:
            # Invalid acoustic outputs must retain group masking instead of
            # crashing the ASR batch (e.g. a NaN waveform).
            valid=[index for index,row in enumerate(quality_rows) if 'error' not in row]
            asr_rows=[{} for _ in range(count)]
            if valid:
                scored=self.asr.score([waves['prediction'][i].numpy() for i in valid],
                                      [waves['target'][i].numpy() for i in valid])
                if len(scored)!=len(valid):raise RuntimeError('Incomplete ASR reward rows')
                for index,row in zip(valid,scored):asr_rows[index]=row
        valid = [i for i, row in enumerate(quality_rows) if 'error' not in row
                 and (not use_enrollment or enrollment_embeddings[enrollment_keys[i]] is not None)]
        nisqa_scores = {}
        if getattr(self, "nisqa", None) is not None:
            values = self.nisqa.score([original["prediction"][i] for i in valid], rate)
            if len(values) != len(valid):
                raise RuntimeError("Incomplete NISQA reward coverage")
            nisqa_scores = dict(zip(valid, values))
        if self.speaker_batch_size > 1:
            prediction = [waves["prediction"][i] for i in valid]
            pred_embeddings = dict(zip(valid, self.embeddings(prediction)))
        rows = []
        for index in range(count):
            try:
                enrollment = enrollment_embeddings.get(enrollment_keys[index])
                if 'error' in quality_rows[index] or (use_enrollment and enrollment is None):
                    raise ValueError(quality_rows[index].get('error','Invalid enrollment embedding'))
                wave = waves["prediction"][index]
                speaker = pred_embeddings[index] if self.speaker_batch_size > 1 else self.embedding(wave)
                if speaker is None:
                    raise ValueError("Invalid speaker embedding")
                row = dict(quality_rows[index], dnsmos_ovrl=self.dns_score(wave))
                if use_enrollment:
                    row["enrollment_similarity"] = float((np.clip(speaker @ enrollment, -1, 1) + 1) / 2)
                if nisqa_scores:
                    row["nisqa"] = nisqa_scores[index]
                if self.speaker_contrast:
                    target_embedding = contrast_embeddings[contrast_keys["target"][index]]
                    interferer_embedding = contrast_embeddings[contrast_keys["interferer"][index]]
                    if target_embedding is None or interferer_embedding is None:
                        raise ValueError("Invalid target/interferer speaker embedding")
                    target_similarity = float(np.clip(speaker @ target_embedding, -1, 1))
                    interferer_similarity = float(np.clip(speaker @ interferer_embedding, -1, 1))
                    row.update(speaker_contrast=target_similarity - interferer_similarity,
                               target_similarity=target_similarity,
                               interferer_similarity=interferer_similarity)
                if asr_rows is not None:
                    if asr_rows[index].get('error'):
                        raise ValueError(asr_rows[index]['error'])
                    row.update(asr_rows[index])
                checked = (*self.names, *(['si_sdr', 'estoi'] if request.get('core', False) else []))
                if not all(np.isfinite(row[name]) for name in checked):
                    raise ValueError('Non-finite reward')
            except ValueError as error:
                # The distributed trainer discards the ENTIRE prompt group.
                # The pilot's strict reward_tensor conversion remains fail-fast.
                row = dict.fromkeys(self.names)
                if self.asr:row['wer_proxy'] = None
                row['error'] = str(error)
            rows.append(row)
        return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dns-model", required=True)
    parser.add_argument("--speaker-model", required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--speaker-batch-size", type=int, default=1)
    parser.add_argument('--asr-model')
    parser.add_argument('--asr-batch-size', type=int, default=8)
    parser.add_argument('--asr-max-new-tokens', type=int, default=128)
    parser.add_argument('--asr-language', default='English')
    parser.add_argument('--speaker-contrast', action='store_true')
    parser.add_argument('--omit-enrollment-reward', action='store_true')
    parser.add_argument('--nisqa-root')
    parser.add_argument('--nisqa-batch-size', type=int, default=4)
    parser.add_argument('--nisqa-optional-packages')
    parser.add_argument('--estoi-reward', action='store_true')
    args = parser.parse_args()
    backend = RewardBackend(args.dns_model, args.speaker_model, args.device, args.workers,
                            args.asr_model, args.asr_batch_size, args.asr_max_new_tokens, args.asr_language,
                            args.speaker_batch_size, speaker_contrast=args.speaker_contrast,
                            enrollment_reward=not args.omit_enrollment_reward, nisqa_root=args.nisqa_root,
                            nisqa_batch_size=args.nisqa_batch_size, nisqa_optional_packages=args.nisqa_optional_packages,
                            estoi_reward=args.estoi_reward)
    print(json.dumps({"ready": True, "providers": backend.speaker.get_providers(),
                      "reward_names": backend.names}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("stop"):
            break
        try:
            score = backend.enrollment_margins if request.get("enrollment_margins") else backend.score
            result = {"rows": score(request)}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            result = {"error": f"{type(error).__name__}: {error}"}
        print(json.dumps(result, allow_nan=False), flush=True)
    backend.pool.shutdown()


if __name__ == "__main__":
    main()
