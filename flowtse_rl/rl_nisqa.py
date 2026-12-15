"""In-memory, single-ended NISQA v2 MOS using the pinned upstream frontend."""
from contextlib import redirect_stdout
from io import BytesIO
from pathlib import Path
import sys

import soundfile as sf
import torch


class NISQAReward:
    def __init__(self, root, device, batch_size=4, optional_packages=None):
        if batch_size < 1:
            raise ValueError("NISQA batch_size must be positive")
        root = Path(root).resolve()
        if not (root / "weights/nisqa.tar").is_file():
            raise FileNotFoundError(root / "weights/nisqa.tar")
        if optional_packages:
            # Upstream imports matplotlib even in inference. Append the existing,
            # Python-ABI-matched packages after the worker's own environment.
            sys.path.append(str(optional_packages))
        sys.path.insert(0, str(root))
        from nisqa import NISQA_lib
        from nisqa.NISQA_model import nisqaModel
        # predict_file constructs one unused dataset row; it loads only the weights.
        with redirect_stdout(sys.stderr):
            runner = nisqaModel(dict(mode="predict_file", deg="in-memory.wav",
                pretrained_model=str(root / "weights/nisqa.tar"), tr_device=device,
                tr_parallel=False, ms_channel=None))
        self.model = runner.model.to(device).eval().requires_grad_(False)
        self.frontend = NISQA_lib
        self.args = runner.args
        self.device = device
        self.batch_size = batch_size

    def features(self, wave, sample_rate):
        a = self.args
        with BytesIO() as file:
            sf.write(file, wave.numpy(), sample_rate, format='WAV', subtype='FLOAT')
            file.seek(0)
            spec = self.frontend.get_librosa_melspec(file, sr=a['ms_sr'], n_fft=a['ms_n_fft'],
                hop_length=a['ms_hop_length'], win_length=a['ms_win_length'],
                n_mels=a['ms_n_mels'], fmax=a['ms_fmax'])
        x, _ = self.frontend.segment_specs("candidate", spec, a['ms_seg_length'], a['ms_seg_hop_length'])
        return x

    @torch.inference_mode()
    def score(self, waves, sample_rate):
        scores = []
        for i in range(0, len(waves), self.batch_size):
            items = [self.features(w, sample_rate) for w in waves[i:i+self.batch_size]]
            lengths = torch.tensor([len(x) for x in items], device=self.device)
            padded = torch.nn.utils.rnn.pad_sequence(items, batch_first=True)
            pred = self.model(padded.to(self.device), lengths)
            scores.extend(pred[:, 0].float().cpu().tolist())
        return scores
