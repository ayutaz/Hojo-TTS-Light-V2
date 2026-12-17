"""参照音声の雑音除去（_common.prepare_reference と adapters の ref_denoise）。

モデルは読まない。ネットワークにも出ない。
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from hojo_jp.eval.adapters import _common, hojo_onnx, hojo_torch
from hojo_jp.eval.chunking import make_chunk_config

SR = 24000


@pytest.fixture(autouse=True)
def _clear_memo() -> None:
    _common._DENOISED.clear()


def _noisy_tone(seconds_noise: float = 1.0, seconds_tone: float = 1.0, seed: int = 0) -> np.ndarray:
    """前半は白色雑音だけ、後半は正弦波（振幅 0.3）+ 同じ白色雑音（標準偏差 0.02）。"""
    rng = np.random.default_rng(seed)
    n_noise, n_tone = int(seconds_noise * SR), int(seconds_tone * SR)
    t = np.arange(n_tone) / SR
    tone = 0.3 * np.sin(2 * np.pi * 220.0 * t)
    wav = np.concatenate([np.zeros(n_noise), tone])
    wav = wav + 0.02 * rng.standard_normal(wav.size)
    return wav.astype(np.float32)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


# -- prepare_reference --------------------------------------------------------------------


def test_denoise_false_returns_the_same_path(tmp_path: Path) -> None:
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), _noisy_tone(), SR)
    cache = tmp_path / "cache"
    assert _common.prepare_reference(str(ref), denoise=False, cache_dir=cache) == str(ref)
    assert not cache.exists()


def test_denoise_lowers_the_energy_of_the_noise_only_part(tmp_path: Path) -> None:
    pytest.importorskip("noisereduce")
    # 定常モードは信号全体から雑音の統計を取るので、音のある区間は短くする（音声と同じ）。
    # 半分の時間鳴り続ける一定の正弦波は、雑音と見なされて消える。
    wav = _noisy_tone(2.0, 0.5)
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), wav, SR)
    out = _common.prepare_reference(str(ref), denoise=True, cache_dir=tmp_path / "cache")
    assert out != str(ref)
    clean, sr = sf.read(out, dtype="float32")
    assert sr == SR and clean.ndim == 1 and clean.size == wav.size
    assert sf.info(out).subtype == "FLOAT"
    # 雑音だけの区間（前半）は大きく下がる（手元では 0.020 -> 0.0006）
    noise_before, noise_after = _rms(wav[:SR]), _rms(clean[:SR])
    assert noise_after < 0.1 * noise_before
    # 正弦波は残り、SN 比は大きく上がる。純音は mask を周波数方向にならす（500 Hz）ぶん
    # 弱まる（手元では 0.41 倍）。音声の SIM が下がらないことは EXP-009 で確かめた。
    tone_before, tone_after = _rms(wav[-SR // 4 :]), _rms(clean[-SR // 4 :])
    assert tone_after > 0.2 * tone_before
    assert tone_after / noise_after > 5 * (tone_before / noise_before)


def test_denoise_averages_channels_and_keeps_the_sample_rate(tmp_path: Path) -> None:
    pytest.importorskip("noisereduce")
    mono = _noisy_tone(0.5, 0.5)
    ref = tmp_path / "stereo.wav"
    sf.write(str(ref), np.stack([mono, mono], axis=1), 16000)
    out = _common.prepare_reference(str(ref), denoise=True, cache_dir=tmp_path / "cache")
    info = sf.info(out)
    assert info.channels == 1 and info.samplerate == 16000 and info.frames == mono.size


def test_denoise_uses_the_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def fake_denoise(wav: Any, sample_rate: int) -> np.ndarray:
        calls.append(int(sample_rate))
        return np.asarray(wav, dtype=np.float32) * 0.5

    monkeypatch.setattr(_common, "denoise_waveform", fake_denoise)
    wav = _noisy_tone(0.2, 0.2)
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), wav, SR)
    cache = tmp_path / "cache"
    first = _common.prepare_reference(str(ref), denoise=True, cache_dir=cache)
    assert Path(first).parent == cache.resolve()
    assert Path(first).name.endswith(f"_{_common.REF_DENOISE_TAG}.wav")
    assert calls == [SR]
    # 同じプロセス内の 2 回目
    assert _common.prepare_reference(str(ref), denoise=True, cache_dir=cache) == first
    # 覚えを消しても（別のプロセス相当）、ファイルのキャッシュを使う
    _common._DENOISED.clear()
    assert _common.prepare_reference(str(ref), denoise=True, cache_dir=cache) == first
    # 別の名前でも内容が同じなら同じキャッシュ
    copy = tmp_path / "copy.wav"
    copy.write_bytes(ref.read_bytes())
    assert _common.prepare_reference(str(copy), denoise=True, cache_dir=cache) == first
    assert calls == [SR]
    # 内容が違えば別のファイル
    other = tmp_path / "other.wav"
    sf.write(str(other), _noisy_tone(0.2, 0.2, seed=1), SR)
    assert _common.prepare_reference(str(other), denoise=True, cache_dir=cache) != first
    assert len(calls) == 2
    assert not list(cache.glob(".*.tmp.wav"))


def test_cache_dir_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(_common.REF_DENOISE_CACHE_ENV, str(tmp_path / "envcache"))
    assert _common.ref_denoise_cache_dir() == (tmp_path / "envcache").resolve()
    monkeypatch.delenv(_common.REF_DENOISE_CACHE_ENV)
    assert _common.ref_denoise_cache_dir() == Path.home() / ".cache/hojo_jp/ref_denoise"


# -- adapters ------------------------------------------------------------------------------


class _FakeModel:
    wav_encoder = types.SimpleNamespace(sample_rate=SR)

    def to(self, **_kw: Any) -> _FakeModel:
        return self

    def eval(self) -> _FakeModel:
        return self


@pytest.fixture()
def spy_prepare(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[str, bool]]:
    """prepare_reference を記録し、denoise=True なら別のパスを返す。"""
    seen: list[tuple[str, bool]] = []
    clean = tmp_path / "clean.wav"

    def fake(path: str, *, denoise: bool, cache_dir: Any = None) -> str:
        seen.append((path, denoise))
        return str(clean) if denoise else path

    monkeypatch.setattr(_common, "prepare_reference", fake)
    return seen


def _ref(tmp_path: Path) -> str:
    ref = tmp_path / "ref.wav"
    sf.write(str(ref), _noisy_tone(0.1, 0.1), SR)
    return str(ref.resolve())


def _torch_synth(ref_denoise: bool, **kw: Any) -> hojo_torch.HojoTorchSynthesizer:
    return hojo_torch.HojoTorchSynthesizer(
        model=_FakeModel(),
        model_dir=Path("/pkg"),
        device="cpu",
        backend="offline",
        diffusion_steps=1,
        reference_audio=None,
        seed=1,
        generation={},
        checkpoint=None,
        ref_denoise=ref_denoise,
        **kw,
    )


def _onnx_synth(ref_denoise: bool, **kw: Any) -> hojo_onnx.HojoOnnxSynthesizer:
    return hojo_onnx.HojoOnnxSynthesizer(
        model=_FakeModel(),
        engine=None,
        model_dir=Path("/pkg"),
        reference_audio=None,
        seed=1,
        qwen_decode="static",
        generation={},
        backends={},
        ref_denoise=ref_denoise,
        **kw,
    )


@pytest.mark.parametrize("make", [_torch_synth, _onnx_synth])
@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("ref_denoise", [False, True])
def test_adapter_passes_the_prepared_reference(
    make: Any,
    chunked: bool,
    ref_denoise: bool,
    spy_prepare: list[tuple[str, bool]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kw = {"chunking": make_chunk_config(4)} if chunked else {}
    synth = make(ref_denoise, **kw)
    used: list[str] = []

    def fake_dispatch(text: str, ref: str, seed: Any) -> np.ndarray:
        used.append(ref)
        return np.zeros(240, dtype=np.float32)

    monkeypatch.setattr(synth, "_dispatch", fake_dispatch)
    monkeypatch.setattr(synth, "_stream", fake_dispatch)
    ref = _ref(tmp_path)
    synth("今日は良い天気です。明日は雨です。", reference_audio=ref)
    assert spy_prepare == [(ref, ref_denoise)]  # 1 回だけ（塊ごとには呼ばない）
    expected = str(tmp_path / "clean.wav") if ref_denoise else ref
    assert used and set(used) == {expected}
    if chunked:
        assert len(used) > 1
    assert synth.info["ref_denoise"] is ref_denoise


def _patch_loading(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_common, "resolve_model_dir", lambda _d: tmp_path)
    monkeypatch.setattr(_common, "check_hf_package", lambda _d: None)
    monkeypatch.setattr(_common, "repo_root", lambda _r=None: tmp_path)
    monkeypatch.setattr(_common, "ensure_sys_path", lambda *_p: None)
    monkeypatch.setattr(_common, "load_hf_model", lambda *_a, **_k: _FakeModel())


@pytest.mark.parametrize("ref_denoise", [False, True])
def test_hojo_torch_factory_takes_ref_denoise(
    ref_denoise: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    _patch_loading(monkeypatch, tmp_path)
    checked: list[bool] = []
    monkeypatch.setattr(_common, "require_noisereduce", lambda: checked.append(True))
    synth = hojo_torch.create(device="cpu", backend="offline", ref_denoise=ref_denoise)
    assert synth.ref_denoise is ref_denoise
    assert checked == ([True] if ref_denoise else [])


@pytest.mark.parametrize("ref_denoise", [False, True])
def test_hojo_onnx_factory_takes_ref_denoise(
    ref_denoise: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("torch")
    _patch_loading(monkeypatch, tmp_path)
    monkeypatch.setenv("HF_MODEL", "unchanged")  # create が書き換える。テストの後に戻す
    checked: list[bool] = []
    monkeypatch.setattr(_common, "require_noisereduce", lambda: checked.append(True))
    engine_mod = types.ModuleType("cpu.engine")
    engine_mod.StreamingEngine = lambda model, **kw: object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cpu", types.ModuleType("cpu"))
    monkeypatch.setitem(sys.modules, "cpu.engine", engine_mod)
    off = {f"onnx_{k}": False for k in ("dit", "vae", "qwen", "prefill")}
    synth = hojo_onnx.create(ref_denoise=ref_denoise, **off)
    assert synth.ref_denoise is ref_denoise
    assert checked == ([True] if ref_denoise else [])


@pytest.mark.parametrize("name", ["hojo_torch", "hojo_onnx"])
def test_factory_checks_noisereduce_before_loading(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> None:
        raise ImportError("noisereduce missing")

    monkeypatch.setattr(_common, "require_noisereduce", missing)
    module = hojo_torch if name == "hojo_torch" else hojo_onnx
    with pytest.raises(ImportError, match="noisereduce"):
        module.create(model_dir=str(tmp_path / "nope"), ref_denoise=True)
