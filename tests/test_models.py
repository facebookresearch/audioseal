# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


import os
import sys
import warnings
from pathlib import Path
from typing import List

import pytest
import soundfile as sf
import torch
import torchaudio
from omegaconf import OmegaConf

from audioseal import AudioSeal
from audioseal.builder import (
    AudioSealDetectorConfig,
    AudioSealWMConfig,
    create_detector,
    create_generator,
)
from audioseal.loader import (
    convert_state_dict_for_scriptable_model,
    load_local_model_config,
)
from audioseal.models import AudioSealDetector, AudioSealWM, MsgProcessor

HAS_TORCHSCRIPT = hasattr(torch.jit, "script")

requires_torchscript = pytest.mark.skipif(
    not HAS_TORCHSCRIPT,
    reason="this PyTorch version does not provide torch.jit.script",
)

if sys.version_info >= (3, 10):
    from audioseal.libs.moshi.modules.seanet import SEANetDecoder, SEANetEncoder
    from audioseal.libs.moshi.modules.streaming import StreamingModule
    from audioseal.libs.moshi.utils import compile as compile_utils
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
def compiled_streaming_generator(streaming_model, monkeypatch):
    # Earlier model tests compile the same forward methods with other shapes.
    torch._dynamo.reset()
    # Forget earlier eager fallbacks, so that the test really compiles.
    monkeypatch.setattr(compile_utils, "_compile_failed", {})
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
    # The eager fallback would make this test pass without compiling anything.
    assert (
        not compile_utils._compile_failed
    ), f"torch.compile fell back to eager: {compile_utils._compile_failed}"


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


@pytest.mark.skipif(sys.version_info < (3, 10), reason="Conversion needs Python 3.10+")
@torch.no_grad()
def test_load_generator_trained_on_older_python(tmp_path, monkeypatch):
    # Before Python 3.10, models are built from the audiocraft modules. With a recent
    # PyTorch, these save weight norm as `parametrizations.weight.original0/1`.
    from audioseal import builder
    from audioseal.libs.audiocraft.modules import seanet
    from audioseal.libs.moshi.utils.compile import no_compile

    config = OmegaConf.to_container(load_local_model_config("audioseal_wm_16bits"))
    config.pop("checkpoint")
    model_config = AudioSeal.parse_config(config, config_type=AudioSealWMConfig)
    model_config.seanet.norm = "weight_norm"
    with monkeypatch.context() as patch:
        patch.setattr(builder, "SEANetEncoder", seanet.SEANetEncoder)
        patch.setattr(builder, "SEANetDecoder", seanet.SEANetDecoder)
        trained = create_generator(model_config)

    path = tmp_path / "generator.pth"
    torch.save({"xp.cfg": config, "model": trained.state_dict()}, path)
    loaded = AudioSeal.load_generator(str(path))

    x = torch.randn(1, 1, 16000)
    message = torch.randint(0, 2, (1, 16))
    # The compiled code is shared by all models, and compiling it again for the small
    # models of other tests takes very long
    with no_compile():
        watermark = loaded(x, message=message)
    torch.testing.assert_close(watermark, trained(x, message=message))


@pytest.mark.parametrize("output_dim", [32, 128])
def test_detector_respects_output_dim(tmp_path, output_dim):
    # A detector trained with a custom `detector.output_dim` (and nbits) must
    # load from its own checkpoint, so the config value cannot be ignored.
    config = OmegaConf.to_container(load_local_model_config("audioseal_detector_16bits"))
    config.pop("checkpoint")
    config["nbits"] = 64
    config["detector"]["output_dim"] = output_dim

    model_config = AudioSeal.parse_config(config, config_type=AudioSealDetectorConfig)
    trained = create_detector(model_config)
    assert trained.detector[1].in_channels == output_dim
    assert trained.detector[1].out_channels == 2 + 64

    path = tmp_path / "detector.pth"
    torch.save({"xp.cfg": config, "model": trained.state_dict()}, path)
    loaded = AudioSeal.load_detector(str(path))
    for key, value in trained.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)

    x = torch.randn(1, 1, 16000)
    torch.testing.assert_close(loaded(x, 16000)[0], trained(x, 16000)[0])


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


def test_audio_shape_validation():
    from audioseal.builder import (
        SEANetDecoder,
        SEANetEncoder,
        SEANetEncoderKeepDimension,
    )

    kwargs = dict(dimension=8, n_filters=2, ratios=[8, 5, 4, 2], lstm=0, norm="none")
    with torch.random.fork_rng():
        torch.manual_seed(42)
        generator = AudioSealWM(
            SEANetEncoder(**kwargs),
            SEANetDecoder(**kwargs),
            MsgProcessor(nbits=16, hidden_size=8),
        ).eval()
        detector = AudioSealDetector(
            SEANetEncoderKeepDimension(**kwargs, output_dim=8), nbits=16
        ).eval()

    x = torch.randn(2, 1, 1600) * 0.1
    with torch.no_grad():
        # Inputs that are not 3-D used to fail deep inside SEANet with
        # "permute(sparse_coo): number of dimensions ..." or a channel mismatch.
        for bad in (x[0], x[:, 0], x[0, 0], x.unsqueeze(0)):
            for model in (generator, detector):
                with pytest.raises(ValueError, match=r"\(batch, channels, samples\)"):
                    model(bad)
        for model in (generator, detector):
            with pytest.raises(ValueError, match="at least one sample"):
                model(x[..., :0])
            with pytest.raises(ValueError, match="1 channel"):
                model(x.repeat(1, 2, 1))
        assert generator(x).shape == x.shape
        result, message = detector.detect_watermark(x)
        assert result.shape == (2,) and message.shape == (2, 16)


def test_message_values(streaming_generator):
    model = streaming_generator
    nbits = model.msg_processor.nbits
    x = torch.randn(1, 1, 1600) * 0.1
    with torch.no_grad():
        # These used to be accepted silently: 2 and -1 select a neighbouring
        # bit's embedding and 0.9 is truncated to 0 by .long().
        for bad in (2, -1, 0.9):
            message = torch.zeros(1, nbits)
            message[0, 3] = bad
            with pytest.raises(ValueError, match="0 or 1"):
                model(x, message=message)
        for dtype in (torch.long, torch.int32, torch.float32, torch.bool):
            message = torch.randint(0, 2, (1, nbits)).to(dtype)
            assert model(x, message=message).shape == x.shape


@pytest.mark.skipif(
    not hasattr(getattr(torch, "compiler", None), "is_compiling")
    or not hasattr(torch, "export"),
    reason="needs torch.export and torch.compiler.is_compiling (PyTorch >= 2.3)",
)
def test_message_check_does_not_break_export():
    # The bit check reads the message values, which don't exist while tracing.
    model = AudioSealWM(
        torch.nn.Identity(), torch.nn.Identity(), MsgProcessor(16, 8)
    ).eval()
    x = torch.randn(2, 8, 320)
    message = torch.randint(0, 2, (2, 16))
    torch.export.export(model, (x,), {"message": message})
    # The eager backend needs no C++ compiler, so this runs everywhere.
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    torch.testing.assert_close(compiled(x, message=message), model(x, message=message))


class _RecordingMsgProcessor(torch.nn.Module):
    """Records the device of each message it receives and returns the hidden
    state unchanged, without reading any values (meta tensors have none)."""

    def __init__(self, nbits: int):
        super().__init__()
        self.nbits = nbits
        self.devices: List[torch.device] = []

    def forward(self, hidden, msg):
        self.devices.append(msg.device)
        return hidden


@pytest.mark.parametrize("shape", [None, (16,), (1, 16), (2, 16)])
def test_message_is_moved_to_audio_device(shape):
    # The meta device stands in for a GPU, so this also runs on CPU-only machines.
    # MsgProcessor is stubbed out so that checks on message values, which meta
    # tensors cannot provide, do not affect this test.
    msg_processor = _RecordingMsgProcessor(nbits=16)
    model = AudioSealWM(torch.nn.Identity(), torch.nn.Identity(), msg_processor)
    x = torch.zeros(2, 8, 320, device="meta")
    # None uses the cached random message, which is created on the CPU.
    message = None if shape is None else torch.zeros(shape, dtype=torch.int32)
    assert model(x, message=message).device.type == "meta"
    assert msg_processor.devices == [x.device]


requires_torch_compile = pytest.mark.skipif(
    sys.version_info < (3, 10) or not hasattr(torch, "compile"),
    reason="needs the moshi streaming modules (Python >= 3.10) and torch.compile",
)


@pytest.fixture
def compile_calls(monkeypatch):
    """Reset the fallback state and record calls to a fake torch.compile."""
    monkeypatch.delenv("NO_TORCH_COMPILE", raising=False)
    monkeypatch.setattr(compile_utils, "_compile_failed", {})
    return []


def _broken_backend(calls):
    """torch.compile succeeds, but the compiled function fails on first call,
    as inductor does when it cannot find a C++ compiler."""
    from torch._dynamo.exc import BackendCompilerFailed

    class FakeInductorError(BackendCompilerFailed):
        def __init__(self):
            RuntimeError.__init__(self, "Compiler: cl is not found.")

    def fake_compile(fun):
        calls.append(fun)

        def compiled(*args, **kwargs):
            raise FakeInductorError()

        return compiled

    return fake_compile


@requires_torch_compile
def test_falls_back_to_eager_when_compiled_call_fails(monkeypatch, compile_calls):
    monkeypatch.setattr(torch, "compile", _broken_backend(compile_calls))

    @compile_utils.torch_compile_lazy
    def double(x):
        return x * 2

    @compile_utils.torch_compile_lazy
    def triple(x):
        return x * 3

    x = torch.arange(4.0)
    with pytest.warns(RuntimeWarning, match="failed for .*double.*cl is not found"):
        assert torch.equal(double(x), x * 2)
    assert list(compile_utils._compile_failed) == [double.__wrapped__]

    # Later calls run eagerly without compiling or warning again.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(double(x), x * 2)
    assert len(compile_calls) == 1

    # Other functions still try to compile on their own.
    with pytest.warns(RuntimeWarning, match="failed for .*triple"):
        assert torch.equal(triple(x), x * 3)
    assert len(compile_calls) == 2


@requires_torch_compile
def test_falls_back_to_eager_when_compile_call_fails(monkeypatch, compile_calls):
    def fake_compile(fun):
        compile_calls.append(fun)
        raise RuntimeError("Windows not yet supported for torch.compile")

    monkeypatch.setattr(torch, "compile", fake_compile)

    @compile_utils.torch_compile_lazy
    def double(x):
        return x * 2

    x = torch.arange(4.0)
    with pytest.warns(RuntimeWarning, match="Windows not yet supported"):
        assert torch.equal(double(x), x * 2)
    assert len(compile_calls) == 1


@requires_torch_compile
def test_fallback_works_on_module_methods(monkeypatch, compile_calls):
    monkeypatch.setattr(torch, "compile", _broken_backend(compile_calls))

    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(3.0))

        @compile_utils.torch_compile_lazy
        def forward(self, x):
            return x * self.weight

    x = torch.arange(4.0)
    with pytest.warns(RuntimeWarning):
        assert torch.equal(Scale()(x), x * 3)


@requires_torch_compile
@pytest.mark.parametrize("error", [ValueError("bad input"), RuntimeError("bad input")])
def test_errors_from_the_function_are_raised_once(monkeypatch, compile_calls, error):
    monkeypatch.setattr(torch, "compile", lambda fun: fun)
    runs = []

    @compile_utils.torch_compile_lazy
    def fail(x):
        runs.append(x)
        raise error

    with pytest.raises(type(error), match="bad input"):
        fail(torch.zeros(1))
    # Not retried eagerly, and compilation stays on for the function.
    assert len(runs) == 1
    assert not compile_utils._compile_failed
