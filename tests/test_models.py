# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
import sys
from pathlib import Path

import pytest
import soundfile as sf
import torch
import torchaudio

from audioseal import AudioSeal
from audioseal.loader import convert_state_dict_for_scriptable_model
from audioseal.models import AudioSealDetector, AudioSealWM, MsgProcessor

HAS_TORCHSCRIPT = hasattr(torch.jit, "script")

requires_torchscript = pytest.mark.skipif(
    not HAS_TORCHSCRIPT,
    reason="this PyTorch version does not provide torch.jit.script",
)

if sys.version_info >= (3, 10):
    from audioseal.libs.moshi.modules.seanet import SEANetDecoder, SEANetEncoder
    from audioseal.libs.moshi.modules.streaming import StreamingModule
    from audioseal.libs.moshi.utils.compile import no_compile


@pytest.fixture
def example_audio():
    # Load the speech sample tracked alongside this test file, so the test
    # suite does not depend on downloading an audio file at runtime. Reading
    # via soundfile also avoids the torchcodec dependency that newer
    # torchaudio versions require for `torchaudio.load`.
    path = Path(__file__).parent / "test.wav"
    data, sr = sf.read(path, always_2d=True)

    wav = torch.from_numpy(data.T.copy()).float()

    # Add batch dimension
    yield wav.expand(2, 1, -1), sr


@pytest.mark.pretrained
def test_detector(example_audio):
    audio, sr = example_audio
    model = AudioSeal.load_generator("audioseal_wm_16bits")
    model.eval()

    secret_message = torch.randint(0, 2, (1, 16), dtype=torch.int32)
    watermark = model.get_watermark(audio, sample_rate=sr, message=secret_message)

    watermarked_audio = audio + watermark

    detector = AudioSeal.load_detector(("audioseal_detector_16bits"))
    detector.eval()
    results, message = detector.detect_watermark(
        watermarked_audio, sample_rate=sr
    )  # noqa

    # Due to non-deterministic decoding, messages are not always the same as message
    print(f"\nOriginal message: {secret_message}")
    print(f"Decoded message: {message}")
    print(
        "Matching bits in decoded and original messages: "
        f"{torch.count_nonzero(torch.eq(message, secret_message)).item()}\n"
    )
    assert torch.count_nonzero(torch.eq(message, secret_message)).item() > 20
    assert torch.all(results > 0.5).item()

    # Try to detect the unwatermarked audio
    results, _ = detector.detect_watermark(audio, sample_rate=sr)  # noqa
    assert torch.all(results < 0.5).item()


@pytest.mark.pretrained
def test_multichannel_audio(example_audio):
    audio, sr = example_audio
    # Two different channels: the right one is quieter and delayed.
    stereo = torch.cat([audio, 0.3 * torch.roll(audio, 800, dims=-1)], dim=1)
    model = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    detector = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    secret_message = torch.randint(0, 2, (2, 16), dtype=torch.int32)

    watermark = model.get_watermark(stereo, sample_rate=sr, message=secret_message)
    assert watermark.shape == stereo.shape
    assert torch.equal(watermark[:, 0], watermark[:, 1])
    # The watermark is the one the mono downmix would get.
    downmix = stereo.mean(dim=1, keepdim=True)
    expected = model.get_watermark(downmix, sample_rate=sr, message=secret_message)
    torch.testing.assert_close(watermark[:, :1], expected)

    results, message = detector.detect_watermark(stereo + watermark, sample_rate=sr)
    assert torch.all(results > 0.5).item()
    assert torch.equal(message, secret_message)
    results, _ = detector.detect_watermark(stereo, sample_rate=sr)
    assert torch.all(results < 0.5).item()


@pytest.mark.pretrained
@pytest.mark.parametrize("channel", [0, 1, -1])
def test_multichannel_audio_channel_selection(example_audio, channel):
    audio, sr = example_audio
    stereo = torch.cat([audio, 0.3 * torch.roll(audio, 800, dims=-1)], dim=1)
    model = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    detector = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    secret_message = torch.randint(0, 2, (2, 16), dtype=torch.int32)

    watermark = model.get_watermark(
        stereo, sample_rate=sr, message=secret_message, channel=channel
    )
    assert watermark.shape == stereo.shape
    # The watermark is computed on the selected channel alone.
    reference = stereo[:, channel].unsqueeze(1)
    expected = model.get_watermark(reference, sample_rate=sr, message=secret_message)
    torch.testing.assert_close(watermark[:, channel].unsqueeze(1), expected)

    results, message = detector.detect_watermark(
        stereo + watermark, sample_rate=sr, channel=channel
    )
    assert torch.all(results > 0.5).item()
    assert torch.equal(message, secret_message)
    results, _ = detector.detect_watermark(stereo, sample_rate=sr, channel=channel)
    assert torch.all(results < 0.5).item()


@pytest.mark.pretrained
def test_multichannel_audio_channel_out_of_range(example_audio):
    audio, sr = example_audio
    stereo = audio.repeat(1, 2, 1)
    model = AudioSeal.load_generator("audioseal_wm_16bits").eval()
    detector = AudioSeal.load_detector("audioseal_detector_16bits").eval()
    with pytest.raises(ValueError, match="out of range"):
        model.get_watermark(stereo, sample_rate=sr, channel=2)
    with pytest.raises(ValueError, match="out of range"):
        detector.detect_watermark(stereo, sample_rate=sr, channel=-3)


@pytest.mark.pretrained
def test_loading_from_hf():
    generator = AudioSeal.load_generator(
        "facebook/audioseal/generator_base.pth", nbits=16
    )
    detector = AudioSeal.load_detector("facebook/audioseal/detector_base.pth", nbits=16)

    assert isinstance(generator, AudioSealWM) and isinstance(
        detector, AudioSealDetector
    )


@pytest.mark.pretrained
@requires_torchscript
def test_jit(example_audio, tmp_path):
    # Test that the audioseal model can be torchscripted
    model = AudioSeal.load_generator("audioseal_wm_16bits")
    model.eval()
    scripted_model = torch.jit.script(model)
    assert isinstance(scripted_model, torch.jit.ScriptModule)
    scripted_model.save(tmp_path / "audioseal_wm_16bits.jit")
    del scripted_model

    detector = AudioSeal.load_detector("audioseal_detector_16bits")
    scripted_detector = torch.jit.script(detector)
    scripted_detector.save(tmp_path / "audioseal_detector_16bits.jit")
    del scripted_detector

    jit_generator = torch.jit.load(tmp_path / "audioseal_wm_16bits.jit")
    jit_detector = torch.jit.load(tmp_path / "audioseal_detector_16bits.jit")
    audio, _ = example_audio

    wm_audio = jit_generator(audio, alpha=0.8)
    result, _ = jit_detector.detect_watermark(wm_audio)
    assert torch.all(result > 0.5).item(), "JIT model failed to detect watermark"

    stereo = audio.repeat(1, 2, 1)
    wm_stereo = jit_generator(stereo, alpha=0.8)
    assert wm_stereo.shape == stereo.shape
    result, _ = jit_detector.detect_watermark(wm_stereo)
    assert torch.all(result > 0.5).item(), "JIT model failed on multi-channel audio"
    wm_first = jit_generator(stereo, alpha=0.8, channel=0)
    result, _ = jit_detector.detect_watermark(wm_first, channel=0)
    assert torch.all(result > 0.5).item(), "JIT model failed with channel selection"


@pytest.fixture
def streaming_model():
    if sys.version_info < (3, 10):
        pytest.skip("Streaming requires Python 3.10 or later")
    kwargs = dict(
        dimension=8,
        n_filters=2,
        ratios=[8, 5, 4, 2],
        lstm=2,
        causal=True,
        norm="none",
        pad_mode="constant",
    )
    # Keep both model initialization and test inputs reproducible without
    # changing the random state of other tests.
    with torch.random.fork_rng():
        torch.manual_seed(42)
        model = AudioSealWM(
            SEANetEncoder(**kwargs),
            SEANetDecoder(**kwargs),
            MsgProcessor(nbits=16, hidden_size=8),
        ).eval()
        yield model


@pytest.fixture
def streaming_generator(streaming_model):
    # Compare state and numerical behavior independently of compilation.
    with no_compile():
        yield streaming_model


@pytest.fixture
def compiled_streaming_generator(streaming_model):
    # Earlier model tests compile the same forward methods with other shapes.
    torch._dynamo.reset()
    try:
        yield streaming_model
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(
    bool(os.environ.get("NO_TORCH_COMPILE")),
    reason="Compilation disabled by NO_TORCH_COMPILE",
)
@pytest.mark.skipif(
    not hasattr(torch, "compile"),
    reason="this PyTorch version does not provide torch.compile",
)
@torch.no_grad()
def test_streaming_compiled(compiled_streaming_generator):
    model = compiled_streaming_generator
    audio = torch.randn(2, 1, 960)
    message = torch.zeros(2, 16, dtype=torch.int32)
    with no_compile():
        expected = model(audio, message=message)
    chunks = audio.split(320, dim=-1)
    with model.streaming(2):
        outputs = [model(chunks[0], message=message)]
        saved = model.get_streaming_state()
    with model.streaming(2):
        model.set_streaming_state(saved)
        outputs.extend(model(chunk, message=message) for chunk in chunks[1:])
    torch.testing.assert_close(
        torch.cat(outputs, dim=-1), expected, atol=1e-5, rtol=1e-5
    )
    with model.streaming(2):
        with pytest.raises(ValueError, match="positive multiple"):
            model(audio[..., :321], message=message)
        actual = model(chunks[0], message=message)
    torch.testing.assert_close(actual, outputs[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("chunk_size", [320, 640, 1600])
@torch.no_grad()
def test_streaming_matches_whole_audio(streaming_generator, chunk_size):
    model = streaming_generator
    audio = torch.randn(2, 1, 3200)
    message = torch.zeros(2, 16, dtype=torch.int32)
    expected = model(audio, message=message)
    with model.streaming(2):
        actual = torch.cat(
            [
                model(chunk, message=message)
                for chunk in audio.split(chunk_size, dim=-1)
            ],
            dim=-1,
        )
        for network in (model.encoder, model.decoder):
            modules = [
                module
                for module in network.modules()
                if isinstance(module, StreamingModule)
            ]
            assert all(module.is_streaming() for module in modules)
            states = network.get_streaming_state()
            assert len(states) == len(modules)
            assert any(
                getattr(state, "previous_h", None) is not None
                for state in states.values()
            )
            assert any(
                getattr(state, "previous", None) is not None
                for state in states.values()
            )
        assert any(
            getattr(state, "partial", None) is not None
            for state in model.decoder.get_streaming_state().values()
        )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert all(
        not module.is_streaming()
        for module in model.modules()
        if isinstance(module, StreamingModule)
    )


@torch.no_grad()
def test_streaming_state_restoration(streaming_generator):
    model = streaming_generator
    audio = torch.randn(2, 1, 1280)
    message = torch.ones(2, 16, dtype=torch.int32)
    with model.streaming(2):
        expected = torch.cat(
            [model(chunk, message=message) for chunk in audio.split(320, dim=-1)],
            dim=-1,
        )
    saved = None
    outputs = []
    for chunk in audio.split(320, dim=-1):
        # Exercise an unrelated stream between chunks of the saved request.
        with model.streaming(2):
            model(-audio, message=message)
        with model.streaming(2):
            if saved is not None:
                model.set_streaming_state(saved)
            outputs.append(model(chunk, message=message))
            saved = model.get_streaming_state()
    torch.testing.assert_close(torch.cat(outputs, dim=-1), expected, atol=0, rtol=0)


@pytest.mark.parametrize("length", [0, 321, 1000])
@torch.no_grad()
def test_streaming_rejects_incomplete_frames(streaming_generator, length):
    model = streaming_generator
    valid = torch.randn(1, 1, model.frame_size)
    message = torch.zeros(1, 16, dtype=torch.int32)
    expected = model(valid, message=message)
    with model.streaming(1):
        with pytest.raises(ValueError, match="positive multiple"):
            model(torch.zeros(1, 1, length), message=message)
        actual = model(valid, message=message)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("remainder", [1, 40, 319])
@torch.no_grad()
def test_streaming_final_frame(streaming_generator, remainder):
    model = streaming_generator
    audio = torch.randn(1, 1, 640 + remainder)
    message = torch.zeros(1, 16, dtype=torch.int32)
    # Match the caller's explicit waveform padding, rather than the separate
    # per-layer padding used by non-streaming inference on a partial frame.
    padded = torch.nn.functional.pad(audio, (0, model.frame_size - remainder))
    expected = model(padded, message=message)[..., : audio.shape[-1]]
    with model.streaming(1):
        first = model(audio[..., :640], message=message)
        tail = torch.nn.functional.pad(
            audio[..., 640:], (0, model.frame_size - remainder)
        )
        last = model(tail, message=message)[..., :remainder]
    torch.testing.assert_close(
        torch.cat([first, last], dim=-1), expected, atol=1e-5, rtol=1e-5
    )


@pytest.mark.pretrained
@pytest.mark.skipif(
    sys.version_info < (3, 10), reason="Streaming requires Python 3.10 or later"
)
@torch.no_grad()
def test_streaming_pretrained(example_audio):
    audio, sr = example_audio
    audio = torchaudio.functional.resample(audio, sr, 16000)[..., :6400]
    model = AudioSeal.load_generator("audioseal_wm_streaming").eval()
    message = torch.zeros(audio.shape[0], 16, dtype=torch.int32)
    with no_compile():
        expected = model(audio, message=message)
        with model.streaming(audio.shape[0]):
            actual = torch.cat(
                [
                    model(chunk, message=message)
                    for chunk in audio.split(model.frame_size, dim=-1)
                ],
                dim=-1,
            )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    detector = AudioSeal.load_detector("audioseal_detector_streaming").eval()
    with no_compile():
        scores, decoded = detector.detect_watermark(actual)
    assert torch.all(scores > 0.5)
    # Match the existing detector test's tolerance for non-deterministic decoding.
    assert torch.count_nonzero(torch.eq(decoded, message)).item() > 20


def test_streaming_state_validation(streaming_generator):
    model = streaming_generator
    with pytest.raises(RuntimeError, match="not streaming"):
        model.get_streaming_state()
    with pytest.raises(RuntimeError, match="not streaming"):
        model.set_streaming_state({})
    with model.streaming(1):
        with pytest.raises(ValueError, match="both encoder and decoder"):
            model.set_streaming_state({"encoder": model.encoder.get_streaming_state()})


def test_streaming_rejects_nested_contexts(streaming_generator):
    model = streaming_generator
    with model.streaming(1):
        with pytest.raises(RuntimeError, match="already streaming"):
            with model.streaming(1):
                pass


def test_non_streaming_custom_modules():
    model = AudioSealWM(torch.nn.Identity(), torch.nn.Identity())
    audio = torch.randn(1, 1, 321)
    torch.testing.assert_close(model(audio), 2 * audio)
    if HAS_TORCHSCRIPT:
        scripted = torch.jit.script(model)
        torch.testing.assert_close(scripted(audio), 2 * audio)
    with pytest.raises(NotImplementedError, match="Streaming not supported"):
        with model.streaming(1):
            pass


@torch.no_grad()
def test_streaming_cleanup_and_reset(streaming_generator):
    model = streaming_generator
    audio = torch.randn(1, 1, 640)
    message = torch.ones(1, 16, dtype=torch.int32)
    with model.streaming(1):
        expected = model(audio, message=message)
        model.encoder.reset_streaming()
        model.decoder.reset_streaming()
        torch.testing.assert_close(
            model(audio, message=message), expected, atol=0, rtol=0
        )
    with pytest.raises(ValueError, match="test exception"):
        with model.streaming(1):
            model(audio, message=message)
            raise ValueError("test exception")
    assert all(
        not module.is_streaming()
        for module in model.modules()
        if isinstance(module, StreamingModule)
    )
    # Decoder entry can fail after the encoder has already entered streaming.
    model.decoder.model[0].causal = False
    with pytest.raises(AssertionError, match="causal"):
        with model.streaming(1):
            pass
    assert all(
        not module.is_streaming()
        for module in model.modules()
        if isinstance(module, StreamingModule)
    )


@torch.no_grad()
@requires_torchscript
def test_streaming_containers_jit(streaming_generator, tmp_path):
    model = streaming_generator
    audio = torch.randn(1, 1, 640)
    message = torch.ones(1, 16, dtype=torch.int32)
    expected = model(audio, message=message)
    scripted = torch.jit.script(model)
    scripted.save(str(tmp_path / "streaming.jit"))
    scripted = torch.jit.load(str(tmp_path / "streaming.jit"))
    scripted.encoder._start_streaming(1)
    scripted.decoder._start_streaming(1)
    with pytest.raises(torch.jit.Error, match="positive multiple"):
        scripted(audio[..., :321], message=message)
    actual = torch.cat(
        [scripted(chunk, message=message) for chunk in audio.split(320, dim=-1)], dim=-1
    )
    scripted.encoder._stop_streaming()
    scripted.decoder._stop_streaming()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Conversion needs Python 3.10+")
def test_convert_state_dict_is_idempotent(streaming_model):
    # Keys already in the scriptable layout must be left alone.
    state_dict = streaming_model.state_dict()
    converted = convert_state_dict_for_scriptable_model(state_dict)
    assert list(converted) == list(state_dict)
    streaming_model.load_state_dict(converted)


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Conversion needs Python 3.10+")
def test_convert_state_dict_old_layout():
    old = {
        "encoder.model.0.conv.conv.weight": 0,
        "encoder.model.0.conv.conv.bias": 1,
        "decoder.model.1.convtr.convtr.weight": 2,
        "encoder.model.0.conv.conv.weight_g": 3,
    }
    assert list(convert_state_dict_for_scriptable_model(old)) == [
        "encoder.model.0.conv.conv.inner_conv.weight",
        "encoder.model.0.conv.conv.inner_conv.bias",
        "decoder.model.1.convtr.convtr.inner_conv.weight",
        "encoder.model.0.conv.conv.inner_conv.weight_g",
    ]


def test_message_batch_size_mismatch(streaming_generator):
    model = streaming_generator
    x = torch.randn(4, 1, 1600) * 0.1
    with torch.no_grad():
        assert model(x).shape == x.shape  # caches a random message for batch 4
        # A cached message of another batch size used to silently turn a
        # batch of 1 into a batch of 4 (or fail obscurely for other sizes).
        with pytest.raises(ValueError, match="batch size"):
            model(x[:1])
        with pytest.raises(ValueError, match="batch size"):
            model(x, message=torch.randint(0, 2, (2, 16)))

        # A single message is still broadcast over the batch.
        assert model(x, message=torch.randint(0, 2, (16,))).shape == x.shape
        assert model(x, message=torch.randint(0, 2, (1, 16))).shape == x.shape


def test_message_length_mismatch(streaming_generator):
    model = streaming_generator
    nbits = model.msg_processor.nbits
    x = torch.randn(1, 1, 1600) * 0.1
    with torch.no_grad():
        # A shorter message used to be silently accepted (dropping the other
        # bits' embeddings), a longer one crashed with "index out of range".
        for bad in (nbits // 2, nbits + 4):
            with pytest.raises(ValueError, match="nbits"):
                model(x, message=torch.randint(0, 2, (1, bad)))
        assert model(x, message=torch.randint(0, 2, (1, nbits))).shape == x.shape
