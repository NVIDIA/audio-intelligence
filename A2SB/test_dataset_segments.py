# This work is licensed under the NVIDIA Source Code License for A2SB.

import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf
import torch

from audio_transforms.transforms import ComplexSpectrogram, SpectrogramDropDCTerm
from datasets.datasets import MixAudioDataset


def identity_mask(spec):
    return spec, torch.ones_like(spec)


class SegmentTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.rng = np.random.default_rng(17)

    def dataset(self, audio, sr, length, target=None, extension="wav"):
        path = self.root / f"audio.{extension}"
        sf.write(path, audio, sr, subtype="PCM_16")
        with (self.root / "clips.csv").open("w", newline="") as stream:
            rows = csv.writer(stream)
            rows.writerow(["split", "file", "duration"])
            rows.writerow(["train", str(path), len(audio) / sr])
        dataset = MixAudioDataset(
            {"clips": {"root_folder": str(self.root), "filename": "clips.csv"}},
            segment_length=length, sampling_rate=target or sr,
            transforms_gt=[ComplexSpectrogram(128, 128, 32), SpectrogramDropDCTerm()],
            transforms_aug=[identity_mask],
        )
        return dataset, path

    def test_exact_segments_match_the_decoded_recording(self):
        for sr, length, ext in [(44100, 130560, "wav"), (16000, 4096, "flac")]:
            with self.subTest(sr=sr):
                data = self.rng.uniform(-0.9, 0.9, (length * 3, 2))
                dataset, path = self.dataset(data, sr, length, extension=ext)
                self.assertEqual(len(dataset), 3)
                expected, _ = librosa.load(path, sr=None)
                with patch("librosa.load", side_effect=AssertionError("full decode")):
                    clips = [dataset[i]["x_0_wav"] for i in range(len(dataset))]
                np.testing.assert_array_equal(torch.cat(clips).numpy(), expected)

    def test_partial_tail_and_random_access(self):
        length = 1024
        audio = self.rng.uniform(-0.9, 0.9, 5 * length - 1)
        dataset, path = self.dataset(audio, 44100, length)
        self.assertEqual(len(dataset), 4)
        expected, _ = sf.read(path, dtype="float32")
        for i in [3, 0, 2, 1, 3]:
            np.testing.assert_array_equal(
                dataset[i]["x_0_wav"].numpy(), expected[i * length:(i + 1) * length]
            )

    def test_resampled_segments_follow_one_continuous_resample(self):
        length = 2048
        data = self.rng.uniform(-0.9, 0.9, length * 6)
        dataset, path = self.dataset(data, 48000, length, target=24000)
        decoded, _ = librosa.load(path, sr=None)
        expected = librosa.resample(decoded, orig_sr=48000, target_sr=24000)
        self.assertEqual(len(dataset), 3)
        for i in range(len(dataset)):
            part = expected[i * length:(i + 1) * length]
            np.testing.assert_array_equal(dataset._read_segment(path, i * length), part)
            # Resampling can overshoot the original peak. Keep normalization
            # per training example, after selecting the target frames.
            normalized = part / max(1.0, np.abs(part).max())
            np.testing.assert_allclose(dataset[i]["x_0_wav"].numpy(), normalized, atol=1e-7)

    def test_short_read_pads_instead_of_repeating_the_previous_segment(self):
        audio = self.rng.uniform(-0.5, 0.5, 1500)
        dataset, path = self.dataset(audio, 16000, 1024)
        expected, _ = sf.read(path, dtype="float32")
        actual = dataset.load_wav_to_torch(path, start_time=1024 / 16000)
        np.testing.assert_array_equal(actual.numpy(), np.pad(expected[1024:], (0, 548)))
