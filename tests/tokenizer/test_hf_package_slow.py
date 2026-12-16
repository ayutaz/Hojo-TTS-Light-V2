"""End-to-end with the published weights: extend -> save -> reload -> one forward (CPU).

Marked ``slow`` and skipped when the snapshot is not in the local HF cache. The exported
package is written to a temporary directory and removed at the end of the test.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open

from hojo_jp.tokenizer.embedding_init import InitStrategy
from hojo_jp.tokenizer.hf_package import EMBED_KEY, export_extended_hf_package

pytestmark = pytest.mark.slow

D_TEXT = "ミヤ'ザキ/ハヤオサンワ|ヨ'ルニ/ホ'ンヲ/ヨ'ンダ"
NEW_CHARS_IN_TEXT = ("ザ", "ヨ", "ホ", "ヲ")


def _embed(path: Path) -> torch.Tensor:
    with safe_open(str(path), framework="pt") as f:
        return f.get_tensor(EMBED_KEY)


def test_export_reload_and_forward(hf_weights_dir: Path) -> None:
    from model.hf_load import load_model_from_hf
    from utils import infer_qwtts_rvq as offline

    original = _embed(hf_weights_dir / "cuda" / "llm" / "model.safetensors")
    assert original.shape == (16385, 1024)

    saved_env = dict(os.environ)
    with tempfile.TemporaryDirectory(prefix="hojo_jp_tok_") as tmp:
        dst = Path(tmp) / "pkg"
        export = export_extended_hf_package(hf_weights_dir, dst, strategy=InitStrategy.RELATED)
        info = export.tokenizer
        assert info.vocab_size == 16385 + 43

        # --- saved package -------------------------------------------------------------
        config = json.loads((dst / "config.json").read_text(encoding="utf-8"))
        assert config["architecture"]["extended_vocab_size"] == info.vocab_size
        assert config["hojo_jp"]["tokenizer_extension"]["base_vocab_size"] == 16385
        extended = _embed(dst / "cuda" / "llm" / "model.safetensors")
        assert extended.shape == (info.vocab_size, 1024)
        assert extended.dtype == original.dtype
        assert torch.equal(extended[:16385], original)
        sp = export.sp_model
        assert torch.equal(extended[info.added["ホ"]], original[sp.piece_to_id("ほ")])
        assert torch.equal(extended[info.added["ザ"]], original[sp.piece_to_id("ざ")])
        # Unchanged parts are linked, not copied.
        assert (dst / "cuda" / "dit").is_symlink()
        assert (dst / "cuda" / "llm" / "online_adapters.safetensors").is_symlink()
        assert not (dst / "cuda" / "llm" / "model.safetensors").is_symlink()

        # --- official loader (infer.py / onnx/infer.py path) ---------------------------
        try:
            args = SimpleNamespace(diffusion_steps=1, cfg_strength=2.0, sway_coefficient=0.0)
            model = load_model_from_hf(dst, args, torch.device("cpu"))
            model.eval()
            tok = model.tokenizer
            assert len(tok) == info.vocab_size
            emb = model.lm.get_input_embeddings().weight
            assert emb.shape[0] == info.vocab_size
            # No implicit resize happened: our rows are what the model uses.
            assert torch.equal(emb.detach().cpu().to(extended.dtype), extended)
            # lm_head is tied to the input embedding (TTS has no separate text head rows).
            assert model.lm.lm_head.weight.data_ptr() == emb.data_ptr()

            # --- one sentence forward ------------------------------------------------
            text_ids = model._tokenize_text(D_TEXT).tolist()
            for ch in NEW_CHARS_IN_TEXT:
                assert info.added[ch] in text_ids, ch
            assert not set(range(15, 271)).intersection(text_ids)

            sr = 24000
            t = torch.arange(int(sr * 1.5)) / sr
            ref_wav = (0.1 * torch.sin(2 * torch.pi * 220.0 * t)).unsqueeze(0)
            ref_len = torch.tensor([ref_wav.shape[-1]])
            with torch.no_grad():
                prefix = offline._build_voice_clone_prefix(model, D_TEXT, ref_wav, ref_len)
                embeds = model._build_inputs_embeds(**prefix)
                out = model.lm.model(inputs_embeds=embeds, return_dict=True)
                hidden = out.last_hidden_state
                stop_logits = model.stop_predictor(
                    hidden[:, -1].to(model.stop_predictor.weight.dtype)
                )
            assert hidden.shape == (1, prefix["input_text_ids"].shape[1], 1024)
            assert torch.isfinite(hidden.float()).all()
            assert torch.isfinite(stop_logits.float()).all()
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
