"""Tests for hojo_jp.eval.mos (no model downloads: fake predictors / sessions only)."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hojo_jp.eval import mos
from hojo_jp.eval.mos import (
    DNSMOSPredictor,
    MOSBackendUnavailable,
    MOSPredictor,
    UTMOS22Predictor,
    UTMOSv2Predictor,
    available_mos_predictors,
    dnsmos_polyfit,
    dnsmos_segments,
    load_mos_predictor,
    predict_mos,
    register_mos_predictor,
)

SR = 16000


def _sine(seconds: float, sr: int = SR, freq: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class _ConstPredictor:
    name = "const"

    def __init__(self, value: float = 3.5) -> None:
        self.value = value

    def predict(self, wav: np.ndarray, sr: int) -> float:
        return self.value


class _DictPredictor:
    name = "multi"

    def predict(self, wav: np.ndarray, sr: int) -> dict[str, float]:
        return {"sig": 3.0, "bak": 4.0}


# --------------------------------------------------------------------------- registry


def test_protocol_runtime_check() -> None:
    assert isinstance(_ConstPredictor(), MOSPredictor)
    assert not isinstance(object(), MOSPredictor)


def test_predict_mos_wraps_float_and_passes_dict() -> None:
    wav = _sine(1.0)
    assert predict_mos(_ConstPredictor(4.25), wav, SR) == {"mos": 4.25}
    assert predict_mos(_DictPredictor(), wav, SR) == {"sig": 3.0, "bak": 4.0}


def test_predict_mos_values_are_python_floats() -> None:
    class _NpPredictor:
        name = "np"

        def predict(self, wav: np.ndarray, sr: int) -> Any:
            return np.float32(2.5)

    out = predict_mos(_NpPredictor(), _sine(0.5), SR)
    assert out == {"mos": 2.5}
    assert type(out["mos"]) is float


def test_builtin_backends_are_registered() -> None:
    names = available_mos_predictors()
    for name in ("utmos22", "utmosv2", "dnsmos"):
        assert name in names


def test_unknown_name_lists_available() -> None:
    with pytest.raises(ValueError) as excinfo:
        load_mos_predictor("no-such-mos")
    msg = str(excinfo.value)
    assert "no-such-mos" in msg
    assert "utmos22" in msg and "dnsmos" in msg


def test_register_custom_predictor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mos, "_REGISTRY", dict(mos._REGISTRY))
    register_mos_predictor("const", lambda value=1.0: _ConstPredictor(value))
    pred = load_mos_predictor("const", value=2.0)
    assert pred.predict(_sine(0.1), SR) == 2.0
    with pytest.raises(ValueError):
        register_mos_predictor("const", lambda: _ConstPredictor())
    register_mos_predictor("const", lambda: _ConstPredictor(3.0), overwrite=True)
    assert load_mos_predictor("const").predict(_sine(0.1), SR) == 3.0


def test_module_import_is_lazy() -> None:
    code = (
        "import sys, hojo_jp.eval.mos; "
        "print(any(m in sys.modules for m in ('torch', 'onnxruntime', 'utmosv2')))"
    )
    root = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


# --------------------------------------------------------------------------- UTMOS22


class _FakeUTMOS:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], str, int]] = []
        self.device: str | None = None

    def to(self, device: str) -> _FakeUTMOS:
        self.device = device
        return self

    def eval(self) -> _FakeUTMOS:
        return self

    def __call__(self, wave: Any, sr: int) -> Any:
        import torch

        self.calls.append((tuple(wave.shape), str(wave.dtype), sr))
        return torch.tensor([3.75])


def test_utmos22_uses_torch_hub_and_returns_float(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    fake = _FakeUTMOS()
    seen: dict[str, Any] = {}

    def fake_load(repo: str, model: str, **kwargs: Any) -> _FakeUTMOS:
        seen.update(repo=repo, model=model, **kwargs)
        return fake

    monkeypatch.setattr(torch.hub, "load", fake_load)
    pred = load_mos_predictor("utmos22", device="cpu")
    assert isinstance(pred, MOSPredictor)
    assert pred.name == "utmos22"
    score = pred.predict(_sine(1.0, sr=24000), 24000)
    assert score == pytest.approx(3.75)
    assert type(score) is float
    assert seen["repo"] == "tarepan/SpeechMOS:v1.2.0"
    assert seen["model"] == "utmos22_strong"
    assert seen["trust_repo"] is True
    assert fake.calls == [((1, 24000), "torch.float32", 24000)]
    assert fake.device == "cpu"


def test_utmos22_accepts_injected_model_and_stereo() -> None:
    fake = _FakeUTMOS()
    pred = UTMOS22Predictor(model=fake)
    stereo = np.stack([_sine(0.5), _sine(0.5)], axis=1)
    assert pred.predict(stereo, SR) == pytest.approx(3.75)
    assert fake.calls[0][0] == (1, SR // 2)


def test_utmos22_hub_failure_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("offline")

    monkeypatch.setattr(torch.hub, "load", boom)
    with pytest.raises(MOSBackendUnavailable, match="SpeechMOS"):
        UTMOS22Predictor()


def test_utmos22_rejects_empty_audio() -> None:
    pred = UTMOS22Predictor(model=_FakeUTMOS())
    with pytest.raises(ValueError):
        pred.predict(np.zeros(0, dtype=np.float32), SR)


# --------------------------------------------------------------------------- UTMOSv2


def test_utmosv2_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "utmosv2", None)
    with pytest.raises(MOSBackendUnavailable, match="utmosv2"):
        load_mos_predictor("utmosv2")


def test_utmosv2_predict_with_data(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    class _Model:
        def predict(self, **kwargs: Any) -> float:
            calls.append(kwargs)
            return 3.1

    fake_mod = types.ModuleType("utmosv2")
    fake_mod.create_model = lambda pretrained=True, **kw: _Model()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "utmosv2", fake_mod)
    pred = load_mos_predictor("utmosv2")
    assert pred.name == "utmosv2"
    assert pred.predict(_sine(1.0), SR) == pytest.approx(3.1)
    assert calls[0]["sr"] == SR
    assert tuple(calls[0]["data"].shape) == (SR,)


def test_utmosv2_falls_back_to_file_input() -> None:
    calls: list[dict[str, Any]] = []

    class _OldModel:
        def predict(self, *, input_path: str) -> float:
            assert Path(input_path).exists()
            calls.append({"input_path": input_path})
            return 2.9

    pred = UTMOSv2Predictor(model=_OldModel())
    assert pred.predict(_sine(0.5), SR) == pytest.approx(2.9)
    assert len(calls) == 1
    assert not Path(calls[0]["input_path"]).exists()  # temp file cleaned up


# --------------------------------------------------------------------------- DNSMOS


def test_dnsmos_polyfit_matches_reference_coefficients() -> None:
    sig, bak, ovr = dnsmos_polyfit(3.0, 4.0, 3.5, personalized=False)
    assert sig == pytest.approx(-0.08397278 * 9 + 1.22083953 * 3 + 0.0052439)
    assert bak == pytest.approx(-0.13166888 * 16 + 1.60915514 * 4 - 0.39604546)
    assert ovr == pytest.approx(-0.06766283 * 12.25 + 1.11546468 * 3.5 + 0.04602535)
    p_sig, _, _ = dnsmos_polyfit(3.0, 4.0, 3.5, personalized=True)
    assert p_sig == pytest.approx(-0.01019296 * 27 + 0.02751166 * 9 + 1.19576786 * 3 - 0.24348726)


def test_dnsmos_segments_short_audio_is_repeated() -> None:
    audio = _sine(3.0)
    segs = dnsmos_segments(audio)
    # 3 s -> 6 s -> 12 s; int(floor(12) - 9.01) + 1 = 3 windows of 9.01 s.
    assert len(segs) == 3
    assert all(s.shape == (144160,) for s in segs)
    np.testing.assert_array_equal(segs[0][: len(audio)], audio)
    np.testing.assert_array_equal(segs[0][len(audio) : 2 * len(audio)], audio)
    np.testing.assert_array_equal(segs[1], np.tile(audio, 4)[SR : SR + 144160])


def test_dnsmos_segments_long_audio() -> None:
    assert len(dnsmos_segments(_sine(9.5))) == 1
    assert len(dnsmos_segments(_sine(12.3))) == 3  # int(12 - 9.01) + 1
    assert len(dnsmos_segments(_sine(13.0))) == 4


class _FakeSession:
    instances: list[_FakeSession] = []

    def __init__(self, path: str, *args: Any, **kwargs: Any) -> None:
        self.path = path
        self.inputs: list[np.ndarray] = []
        _FakeSession.instances.append(self)

    def run(self, output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        x = feeds["input_1"]
        self.inputs.append(x)
        k = len(self.inputs)
        if self.path.endswith("model_v8.onnx"):
            return [np.array([[3.0 + k]], dtype=np.float32)]
        return [np.array([[2.0 + k, 3.0 + k, 2.5 + k]], dtype=np.float32)]


@pytest.fixture
def fake_ort(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    import onnxruntime

    _FakeSession.instances = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", _FakeSession)
    primary = tmp_path / "sig_bak_ovr.onnx"
    p808 = tmp_path / "model_v8.onnx"
    primary.write_bytes(b"fake")
    p808.write_bytes(b"fake")
    return primary, p808


def test_dnsmos_requires_existing_model_path(tmp_path: Path) -> None:
    with pytest.raises(MOSBackendUnavailable, match="sig_bak_ovr.onnx"):
        DNSMOSPredictor(primary_model_path=tmp_path / "missing.onnx")
    with pytest.raises(TypeError):
        load_mos_predictor("dnsmos")


def test_dnsmos_p835_windows_polyfit_and_mean(fake_ort: tuple[Path, Path]) -> None:
    primary, _ = fake_ort
    pred = load_mos_predictor("dnsmos", primary_model_path=primary)
    assert pred.name == "dnsmos"
    out = pred.predict(_sine(3.0), SR)
    assert isinstance(out, dict)
    assert set(out) == {"sig", "bak", "ovrl"}
    sess = _FakeSession.instances[0]
    assert len(sess.inputs) == 3
    assert all(x.shape == (1, 144160) and x.dtype == np.float32 for x in sess.inputs)
    exp = [dnsmos_polyfit(2.0 + k, 3.0 + k, 2.5 + k, personalized=False) for k in (1, 2, 3)]
    assert out["sig"] == pytest.approx(np.mean([e[0] for e in exp]))
    assert out["bak"] == pytest.approx(np.mean([e[1] for e in exp]))
    assert out["ovrl"] == pytest.approx(np.mean([e[2] for e in exp]))


def test_dnsmos_resamples_to_16k(fake_ort: tuple[Path, Path]) -> None:
    primary, _ = fake_ort
    pred = DNSMOSPredictor(primary_model_path=primary)
    pred.predict(_sine(9.5, sr=48000), 48000)
    sess = _FakeSession.instances[0]
    assert len(sess.inputs) == 1  # 9.5 s at 16 kHz -> one window


def test_dnsmos_p808_melspec_input(fake_ort: tuple[Path, Path]) -> None:
    primary, p808 = fake_ort
    pred = DNSMOSPredictor(primary_model_path=primary, p808_model_path=p808)
    out = pred.predict(_sine(9.5), SR)
    assert isinstance(out, dict)
    assert set(out) == {"sig", "bak", "ovrl", "p808"}
    assert out["p808"] == pytest.approx(4.0)
    p808_sess = [s for s in _FakeSession.instances if s.path.endswith("model_v8.onnx")][0]
    feat = p808_sess.inputs[0]
    # audio_seg[:-160] = 144000 samples, center pad 160 each side, n_fft 321, hop 160
    # -> 1 + (144320 - 321) // 160 = 900 frames x 120 mels (model_v8 input shape).
    assert feat.shape == (1, 900, 120)
    assert feat.dtype == np.float32
    # (power_to_db(ref=max, top_db=80) + 40) / 40 lies in [-1, 1].
    assert feat.max() == pytest.approx(1.0, abs=1e-5)
    assert feat.min() >= -1.0 - 1e-5


def test_dnsmos_rejects_empty_audio(fake_ort: tuple[Path, Path]) -> None:
    primary, _ = fake_ort
    pred = DNSMOSPredictor(primary_model_path=primary)
    with pytest.raises(ValueError):
        pred.predict(np.zeros(0, dtype=np.float32), SR)
