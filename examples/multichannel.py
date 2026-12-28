# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Example of watermarking multi-channel (e.g. stereo) audio with the mono AudioSeal
# models: compute the watermark on one mono reference signal, then add it to every
# channel. The models are not trained on stereo distortions, so check that the result
# is robust enough for your use case.
#
# Run a demo with: python examples/multichannel.py
import typing as tp

import torch

from audioseal.models import AudioSealDetector, AudioSealWM


def to_mono(wav: torch.Tensor, channel: tp.Optional[int] = None) -> torch.Tensor:
    """
    Reduce audio of shape (batch, channels, frames) to (batch, 1, frames): the mean over
    the channels by default, or only the given channel.
    """
    if channel is None:
        return wav.mean(dim=1, keepdim=True)
    return wav[:, channel].unsqueeze(1)


def add_watermark(
    generator: AudioSealWM,
    wav: torch.Tensor,
    message: tp.Optional[torch.Tensor] = None,
    channel: tp.Optional[int] = None,
) -> torch.Tensor:
    """Compute the watermark on the mono reference and add it to every channel."""
    # (batch, 1, frames) broadcasts over the channels
    return wav + generator.get_watermark(to_mono(wav, channel), message=message)


def detect_watermark(
    detector: AudioSealDetector,
    wav: torch.Tensor,
    channel: tp.Optional[int] = None,
) -> tp.Tuple[torch.Tensor, torch.Tensor]:
    """Detect the watermark in the mono reference."""
    return detector.detect_watermark(to_mono(wav, channel))


if __name__ == "__main__":
    from pathlib import Path

    import soundfile as sf

    from audioseal import AudioSeal

    path = Path(__file__).parent.parent / "tests" / "test.wav"
    data, _ = sf.read(path, always_2d=True, dtype="float32")  # 16 kHz speech
    mono = torch.from_numpy(data.T.copy())[None, :1]
    # Make it stereo, with a quieter and delayed right channel
    stereo = torch.cat([mono, 0.3 * torch.roll(mono, 800, dims=-1)], dim=1)

    generator = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    detector = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    message = torch.randint(0, 2, (1, 16), dtype=torch.int32)

    for channel in (None, 0):
        watermarked = add_watermark(generator, stereo, message, channel)
        assert watermarked.shape == stereo.shape
        prob, decoded = detect_watermark(detector, watermarked, channel)
        clean_prob, _ = detect_watermark(detector, stereo, channel)
        bits = int((decoded == message).sum())
        print(
            f"channel={channel}: watermarked {prob.item():.3f} ({bits}/16 bits), "
            f"clean {clean_prob.item():.3f}"
        )
        assert prob.item() > 0.5 > clean_prob.item()
