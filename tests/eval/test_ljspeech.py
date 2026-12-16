"""LJSpeech-format importer (metadata.csv + wavs/) for quick real-audio checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hojo_jp.eval.audio import save_audio
from hojo_jp.eval.ljspeech import ljspeech_eval_set


def test_ljspeech_eval_set(tmp_path: Path) -> None:
    (tmp_path / "metadata.csv").write_text(
        "a_001|今日は晴れ。\nb_002|spk|価格は100円。\nc_003|音声なし。\n", encoding="utf-8"
    )
    save_audio(tmp_path / "wavs" / "a_001.wav", np.zeros(1600, dtype=np.float32), 16000)
    save_audio(tmp_path / "wavs" / "b_002.wav", np.zeros(1600, dtype=np.float32), 16000)
    s = ljspeech_eval_set(tmp_path, name="toy", limit=5)
    assert [it.id for it in s.items] == ["a_001", "b_002"]  # rows without audio are skipped
    assert s.items[1].text == "価格は100円。" and s.items[1].speaker == "spk"
    assert s.items[1].category == "number"
    assert Path(s.items[0].target_audio or "").is_absolute()
    assert len(ljspeech_eval_set(tmp_path, name="toy", limit=1).items) == 1
