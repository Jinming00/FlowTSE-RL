"""Fast in-memory multi-metric reward scorer aligned with full TEST evaluation:
- ESTOI (intelligibility -> ESTOI↑, WER↓)
- Wideband PESQ (perceptual quality -> PESQ↑, WER↓)
- WeSpeaker ResNet221-LM enrollment similarity (注册 SIM↑)
- DNSMOS OVRL + P.808 (perceptual naturalness -> OVRL↑, P808↑)
"""
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import torch
import torchaudio
from torchaudio.compliance.kaldi import fbank

from flowtse_rl.scoring.dnsmos import DNSMOS, INPUT_LENGTH


def _estoi_pesq_one(args):
    est_16k, ref_16k = args
    from pesq import pesq as pesq_fn
    from pystoi import stoi as stoi_fn
    # Peak normalize like flowtse_rl/scoring/cpu.py? Use raw aligned 16k just like metrics.py
    try:
        e_val = float(stoi_fn(ref_16k, est_16k, 16000, extended=True))
        if not math.isfinite(e_val):
            e_val = float("nan")
    except Exception:
        e_val = float("nan")
    try:
        p_val = float(pesq_fn(16000, ref_16k, est_16k, "wb"))
        if not math.isfinite(p_val):
            p_val = float("nan")
    except Exception:
        p_val = float("nan")
    return e_val, p_val


def _dnsmos_prep_one(audio_16k):
    """Prepare 1-hop 9.01s segment and P.808 mel features for a <=9s clip."""
    fs = 16000
    len_samples = int(INPUT_LENGTH * fs)  # 144160
    audio = np.asarray(audio_16k, dtype=np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        audio = np.zeros(len_samples, dtype=np.float32)
    if len(audio) < len_samples:
        reps = math.ceil(len_samples / len(audio))
        audio = np.tile(audio, reps)
    seg = audio[:len_samples]
    mel = librosa.feature.melspectrogram(
        y=seg[:-160], sr=fs, n_fft=321, hop_length=160, n_mels=120
    )
    mel_db = ((librosa.power_to_db(mel, ref=np.max) + 40.0) / 40.0).T.astype(np.float32)
    return seg.astype(np.float32), mel_db


def _wespeaker_fbank_one(audio_16k):
    """Exact WeSpeaker ResNet221-LM Kaldi fbank80 + utterance CMN."""
    wav = torch.from_numpy(np.asarray(audio_16k, dtype=np.float32)).unsqueeze(0)
    if wav.shape[-1] < 400:
        wav = torch.nn.functional.pad(wav, (0, 400 - wav.shape[-1]))
    # Scale to int16 amplitude matching torchaudio.load(normalize=False)
    wav = wav * 32768.0
    feats = fbank(
        wav, num_mel_bins=80, frame_length=25, frame_shift=10,
        sample_frequency=16000, window_type="hamming", dither=0.0,
        use_energy=False,
    )
    feats = feats - feats.mean(dim=0)
    return feats.unsqueeze(0).numpy().astype(np.float32)


class CompositeRewardScorer:
    """Computes ESTOI, PESQ, WeSpeaker enrollment SIM, and DNSMOS (OVRL, P808)."""

    def __init__(
        self,
        root: Path,
        device: str = "cuda",
        workers: int = 8,
        w_estoi: float = 0.40,
        w_pesq: float = 0.30,
        w_sim: float = 0.15,
        w_dnsmos: float = 0.15,
        w_asr: float = 0.0,
    ):
        self.root = Path(root)
        self.device = device
        self.workers = workers
        self.w_estoi = w_estoi
        self.w_pesq = w_pesq
        self.w_sim = w_sim
        self.w_dnsmos = w_dnsmos
        self.w_asr = w_asr
        self.pool = ThreadPoolExecutor(max_workers=workers)

        self.asr_model = None
        if w_asr > 0:
            import logging
            logging.getLogger("transformers").setLevel(logging.ERROR)
            from flowtse_rl.scoring.asr import configure_audio_only_transformers
            configure_audio_only_transformers()
            from qwen_asr import Qwen3ASRModel
            asr_dir = self.root / "pretrained" / "qwen3-asr"
            self.asr_model = Qwen3ASRModel.from_pretrained(
                str(asr_dir),
                local_files_only=True,
                dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map="cuda:0" if device == "cuda" else "cpu",
                max_inference_batch_size=16,
                max_new_tokens=96,
            )

        # ONNX sessions on CUDA (or CPU fallback if requested)
        self.dnsmos = None
        if w_dnsmos > 0:
            dns_dir = self.root / "pretrained" / "dnsmos"
            self.dnsmos = DNSMOS(
                str(dns_dir / "sig_bak_ovr.onnx"),
                str(dns_dir / "model_v8.onnx"),
                device=device,
            )

        self.ws_sess = None
        if w_sim > 0:
            ws_path = self.root / "pretrained" / "wespeaker" / "voxceleb_resnet221_LM.onnx"
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            providers = (
                [("CUDAExecutionProvider", {"device_id": 0, "use_tf32": 0})]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self.ws_sess = ort.InferenceSession(str(ws_path), sess_options=opts, providers=providers)

    def close(self):
        self.pool.shutdown(wait=False)

    def _ws_embed_list(self, wavs_16k):
        feats_list = list(self.pool.map(_wespeaker_fbank_one, wavs_16k))
        # Group by exact frame count (no padding)
        groups = {}
        for idx, f in enumerate(feats_list):
            groups.setdefault(f.shape[1], []).append(idx)
        embs = [None] * len(feats_list)
        for _, indices in groups.items():
            batch = np.concatenate([feats_list[i] for i in indices], axis=0)
            out = self.ws_sess.run(["embs"], {"feats": batch})[0]
            for i, e in zip(indices, out):
                embs[i] = e.astype(np.float64)
        return embs

    def _dnsmos_score_list(self, wavs_16k):
        prepped = list(self.pool.map(_dnsmos_prep_one, wavs_16k))
        ovrl_list, p808_list = [], []
        # Run ONNX sessions (check batch support via 1-by-1 safe path: ~0.5ms each on H100)
        for seg, mel_db in prepped:
            p808_val = float(self.dnsmos.p808_onnx_sess.run(None, {"input_1": mel_db[np.newaxis, :, :]})[0][0][0])
            sig_r, bak_r, ovr_r = self.dnsmos.onnx_sess.run(None, {"input_1": seg[np.newaxis, :]})[0][0]
            _, _, ovr_poly = self.dnsmos.get_polyfit_val(sig_r, bak_r, ovr_r, False)
            ovrl_list.append(float(ovr_poly))
            p808_list.append(float(p808_val))
        return np.array(ovrl_list, dtype=np.float64), np.array(p808_list, dtype=np.float64)

    @torch.no_grad()
    def score_batch(self, pred_waves_24k, ref_waves_24k, enroll_waves_24k, group: int):
        """Score P*G predictions against P*G targets and P unique enrollments.

        Args:
            pred_waves_24k: list of length P*G of 1D tensors at 24kHz (GPU or CPU).
            ref_waves_24k: list of length P*G of 1D tensors at 24kHz.
            enroll_waves_24k: list of length P (unique per prompt) of 1D tensors at 24kHz.
            group: candidates per prompt G.
        Returns:
            dict with keys: 'reward', 'estoi', 'pesq', 'sim_enroll', 'ovrl', 'p808'
            each as np.ndarray of shape [P, G].
        """
        n = len(pred_waves_24k)
        assert n == len(ref_waves_24k)
        prompts = len(enroll_waves_24k)
        assert prompts * group == n

        # Fast GPU resampling 24kHz -> 16kHz
        def to_16k_np(waves):
            out = []
            for w in waves:
                wt = w.detach().float()
                if wt.device.type != "cuda" and self.device == "cuda":
                    wt = wt.cuda(non_blocking=True)
                w16 = torchaudio.functional.resample(wt, 24000, 16000)
                out.append(w16.cpu().numpy())
            return out

        pred_16k = to_16k_np(pred_waves_24k)
        # Only resample each unique ref once per prompt!
        unique_ref_16k = to_16k_np([ref_waves_24k[p * group] for p in range(prompts)])
        ref_16k = [unique_ref_16k[p] for p in range(prompts) for _ in range(group)]

        # 1. Launch CPU ESTOI + PESQ asynchronously so it overlaps with GPU WeSpeaker/DNSMOS/Qwen3-ASR
        ep_futs = [self.pool.submit(_estoi_pesq_one, pair) for pair in zip(pred_16k, ref_16k)]



        # 2. WeSpeaker enrollment similarity (注册 SIM)
        if self.device == 'cuda' and torch.cuda.memory_reserved() > 20 * 1024**3:
            torch.cuda.empty_cache()
        if self.ws_sess is not None:
            enroll_16k = to_16k_np(enroll_waves_24k)
            enr_embs = self._ws_embed_list(enroll_16k)
            pred_embs = self._ws_embed_list(pred_16k)
            sim = np.zeros((prompts, group), dtype=np.float64)
            for p in range(prompts):
                e_enr = enr_embs[p]
                n_enr = np.linalg.norm(e_enr)
                for g in range(group):
                    e_pred = pred_embs[p * group + g]
                    denom = n_enr * np.linalg.norm(e_pred)
                    if np.isfinite(denom) and denom > 0:
                        cos = float(np.clip(np.dot(e_pred, e_enr) / denom, -1.0, 1.0))
                        sim[p, g] = (cos + 1.0) / 2.0
                    else:
                        sim[p, g] = 0.5
        else:
            sim = np.zeros((prompts, group), dtype=np.float64)

        # 3. DNSMOS (OVRL & P808)
        if self.dnsmos is not None:
            ovrl, p808 = self._dnsmos_score_list(pred_16k)
            ovrl = ovrl.reshape(prompts, group)
            p808 = p808.reshape(prompts, group)
        else:
            ovrl = np.zeros((prompts, group), dtype=np.float64)
            p808 = np.zeros((prompts, group), dtype=np.float64)

        # 4. Qwen3-ASR WER+CER accuracy against aligned clean target audio
        asr_acc = np.zeros((prompts, group), dtype=np.float64)
        wer_proxy = np.zeros((prompts, group), dtype=np.float64)
        if self.asr_model is not None:
            from jiwer import cer as cer_fn, wer as wer_fn
            from flowtse_rl.scoring.asr import normalize_text

            def _prep_asr_wav(w):
                a = np.nan_to_num(np.asarray(w, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if a.size < 1600:
                    a = np.pad(a, (0, 1600 - a.size))
                return (a, 16000)

            clips = [_prep_asr_wav(w) for w in unique_ref_16k] + [_prep_asr_wav(w) for w in pred_16k]
            outs = self.asr_model.transcribe(audio=clips, language=["English"] * len(clips))
            if isinstance(outs, (str, dict)) or hasattr(outs, "text"):
                outs = [outs]
            texts = []
            for o in outs:
                raw = o if isinstance(o, str) else (o.get("text", o.get("transcription", "")) if isinstance(o, dict) else o.text)
                texts.append(normalize_text(raw))
            ref_texts = texts[:prompts]
            pred_texts = texts[prompts:]
            for p in range(prompts):
                r_txt = ref_texts[p]
                for g in range(group):
                    h_txt = pred_texts[p * group + g]
                    if r_txt:
                        w_err = float(wer_fn(r_txt, h_txt))
                        c_err = float(cer_fn(r_txt, h_txt))
                        wer_proxy[p, g] = min(max(w_err, 0.0), 2.0)
                        asr_acc[p, g] = 0.5 * max(0.0, 1.0 - w_err) + 0.5 * max(0.0, 1.0 - c_err)
                    else:
                        wer_proxy[p, g] = 0.0 if not h_txt else 1.0
                        asr_acc[p, g] = 1.0 if not h_txt else 0.0

        # Collect async CPU ESTOI + PESQ results
        ep = [f.result() for f in ep_futs]
        estoi = np.array([x[0] for x in ep], dtype=np.float64).reshape(prompts, group)
        pesq = np.array([x[1] for x in ep], dtype=np.float64).reshape(prompts, group)
        for arr, default in ((estoi, 0.5), (pesq, 1.5)):
            for p in range(prompts):
                bad = ~np.isfinite(arr[p])
                if bad.any():
                    good = arr[p][~bad]
                    arr[p][bad] = float(good.mean()) if good.size > 0 else default

        # Normalized components in ~[0, 1]
        estoi_norm = np.clip(estoi, 0.0, 1.0)
        pesq_norm = np.clip((pesq - 1.0) / 3.5, 0.0, 1.0)
        sim_norm = np.clip(sim, 0.0, 1.0)
        dnsmos_norm = 0.5 * np.clip((ovrl - 1.0) / 4.0, 0.0, 1.0) + 0.5 * np.clip((p808 - 1.0) / 4.0, 0.0, 1.0)

        reward = (
            self.w_estoi * estoi_norm
            + self.w_pesq * pesq_norm
            + self.w_sim * sim_norm
            + self.w_dnsmos * dnsmos_norm
            + self.w_asr * asr_acc
        )
        return {
            "reward": reward.astype(np.float32),
            "estoi": estoi.astype(np.float32),
            "pesq": pesq.astype(np.float32),
            "sim_enroll": sim.astype(np.float32),
            "ovrl": ovrl.astype(np.float32),
            "p808": p808.astype(np.float32),
            "asr_acc": asr_acc.astype(np.float32),
            "wer_proxy": wer_proxy.astype(np.float32),
        }
