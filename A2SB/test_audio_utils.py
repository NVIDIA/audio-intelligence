import unittest

import torch

from audio_utils import phase_R_to_channels, phase_channels_to_R, wav_to_stft


class PhaseLayoutTests(unittest.TestCase):
    def test_single_waveform_matches_batch_of_one(self):
        waveform = torch.linspace(-1, 1, 2048)
        _, phase = wav_to_stft(waveform, 128, 32, 128)
        single = phase_R_to_channels(phase)
        batch = phase_R_to_channels(phase.unsqueeze(0))
        self.assertEqual(single.shape, (4, *phase.shape[:2]))
        torch.testing.assert_close(single, batch[0])
        torch.testing.assert_close(phase_channels_to_R(single), phase)
        torch.testing.assert_close(phase_channels_to_R(batch), phase.unsqueeze(0))

    def test_unbatched_channels_restore_matrix_order(self):
        channels = torch.arange(24).reshape(4, 2, 3)
        matrices = phase_channels_to_R(channels)
        self.assertEqual(matrices.shape, (2, 3, 2, 2))
        torch.testing.assert_close(matrices[0, 0].flatten(), channels[:, 0, 0])
