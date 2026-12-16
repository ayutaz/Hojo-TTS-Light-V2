"""CuteTTS-jp compatible evaluation sets.

CuteTTS-jp (https://github.com/ayutaz/CuteTTS-jp, Apache-2.0) scores its models on
``data/eval/eval_set_v3.json``: 600 ``in_domain`` gol-dataset lines + 12 ``out_of_domain``
+ 10 ``phonetic`` fixed sentences, built by ``scripts/build_eval_set.py`` with
``--in-domain-count 600 --scan-limit 4000000 --seed 20260903
--train-manifest data/manifests/all_clustered.jsonl``. That file is not public, and the
gol-dataset text has no licence statement, so it is never stored in this repository.
Three ways to get a comparable set:

1. :func:`convert_cutetts_eval_json` -- convert the original file once it is found
   (ids ``f"{subset}-{index:03d}"`` keep the CuteTTS row keys).
2. :func:`build_cutetts_v3` -- rebuild with the same selection algorithm
   (:func:`pick_in_domain`, a faithful port). Identical only if the gol ``metadata.tsv``
   *and* the CuteTTS-jp training manifest are identical.
3. :func:`build_cutetts_fixed_set` -- the 22 fixed sentences (Apache-2.0) with
   hand-checked readings; these are the same in every CuteTTS-jp eval set version.

:func:`convert_asr_floor_items` converts ``measure_asr_floor.py --build``'s ``items.json``
(human recordings, 40 plain + 40 digit lines) into an EvalSet with ``target_audio``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hojo_jp.eval.manifest import EvalItem, EvalSet, save_eval_set
from hojo_jp.eval.sets.cutetts_rules import (
    KANA_KANJI_RE,
    contains_markup,
    generic_speaker_ids,
    gol_speaker_hash,
    has_lexical_content,
    has_name_placeholder,
    is_punctuation_only,
    normalized_text_key,
)

__all__ = [
    "CUTETTS_V3_COUNT",
    "CUTETTS_V3_SCAN_LIMIT",
    "CUTETTS_V3_SEED",
    "OUT_OF_DOMAIN",
    "PHONETIC",
    "build_cutetts_fixed_set",
    "build_cutetts_v3",
    "build_cutetts_v3_payload",
    "contains_markup",
    "convert_asr_floor_items",
    "convert_cutetts_eval_json",
    "convert_cutetts_payload",
    "gol_speaker_hash",
    "has_lexical_content",
    "has_name_placeholder",
    "is_punctuation_only",
    "load_train_manifest_keys",
    "normalized_text_key",
    "pick_in_domain",
]

CUTETTS_REPO = "https://github.com/ayutaz/CuteTTS-jp"
#: ``build_eval_set.py`` arguments that produced ``eval_set_v3.json``.
CUTETTS_V3_COUNT = 600
CUTETTS_V3_SEED = 20260903
CUTETTS_V3_SCAN_LIMIT = 4_000_000

#: CuteTTS-jp subset -> Hojo category. CuteTTS aggregates per subset, so the subset is
#: kept verbatim; out_of_domain also has proper nouns but is mostly numerals.
SUBSET_CATEGORY: dict[str, str] = {
    "in_domain": "normal",
    "out_of_domain": "number",
    "phonetic": "phonetic",
}
ASR_FLOOR_GROUP_CATEGORY: dict[str, str] = {"plain": "normal", "digit": "number"}

_FIXED_SOURCE = "CuteTTS-jp scripts/build_eval_set.py (Apache-2.0, Copyright 2026 ayutaz)"
_GOL_SOURCE = "gol-dataset (midralab/gol-dataset)"


def _sw(reading: str, *swaps: tuple[str, str]) -> str:
    """Full-sentence alternative reading: apply each ``(old, new)`` replacement once."""
    out = reading
    for old, new in swaps:
        if old not in out:
            raise ValueError(f"{old!r} not in {reading!r}")
        out = out.replace(old, new, 1)
    return out


# (text, hand-checked reading, full-sentence alternative readings). Reading convention:
# pronunciation katakana (は→ワ, を→オ, へ→エ), no punctuation, long vowels as ``ー``
# (same as pyopenjtalk ``g2p(kana=True)``).
_OOD: list[tuple[str, str, list[str]]] = []
_PHON: list[tuple[str, str, list[str]]] = []


def _ood(text: str, reading: str, *alts: tuple[tuple[str, str], ...]) -> None:
    _OOD.append((text, reading, [_sw(reading, *a) for a in alts]))


def _phon(text: str, reading: str, *alts: tuple[tuple[str, str], ...]) -> None:
    _PHON.append((text, reading, [_sw(reading, *a) for a in alts]))


# --- out_of_domain: numerals, dates, units, proper nouns (12) -------------------------
_ood(
    "今日は八月三十一日、気温は摂氏三十二度です。",
    "キョーワハチガツサンジューイチニチキオンワセッシサンジューニドデス",
)
_ood(
    "会議は午後二時十五分から第三会議室で行います。",
    "カイギワゴゴニジジューゴフンカラダイサンカイギシツデオコナイマス",
)
_ood(
    "東京都渋谷区の人口はおよそ二十三万人です。",
    "トーキョートシブヤクノジンコーワオヨソニジューサンマンニンデス",
)
_ood(
    "価格は千二百八十円、消費税込みです。",
    "カカクワセンニヒャクハチジューエンショーヒゼーコミデス",
)
_ood(
    "新幹線のぞみ百三十七号は九時四十二分に発車します。",
    "シンカンセンノゾミヒャクサンジューナナゴーワクジヨンジューニフンニハッシャシマス",
    (("サンジューナナゴー", "サンジューシチゴー"),),
)
_ood(
    "この製品の型番はエーピー三千五百二十です。",
    "コノセーヒンノカタバンワエーピーサンゼンゴヒャクニジューデス",
)
_ood(
    "売上高は前年比百十五パーセントに達しました。",
    "ウリアゲダカワゼンネンヒヒャクジューゴパーセントニタッシマシタ",
)
_ood(
    "北緯三十五度、東経百三十九度の地点です。",
    "ホクイサンジューゴドトーケーヒャクサンジューキュードノチテンデス",
)
_ood(
    "彼は千九百八十七年に大阪府堺市で生まれました。",
    "カレワセンキューヒャクハチジューナナネンニオーサカフサカイシデウマレマシタ",
    (("ハチジューナナネン", "ハチジューシチネン"),),
)
_ood(
    "全長二十三点五メートル、重量は四トンあります。",
    "ゼンチョーニジューサンテンゴメートルジューリョーワヨントンアリマス",
)
_ood(
    "電話番号は零三の千二百三十四の五千六百七十八です。",
    "デンワバンゴーワゼロサンノセンニヒャクサンジューヨンノゴセンロッピャクナナジューハチデス",
    (("ゼロサン", "レーサン"),),
    (("ナナジューハチ", "シチジューハチ"),),
)
_ood(
    "第七十二回全国大会は名古屋で開催されます。",
    "ダイナナジューニカイゼンコクタイカイワナゴヤデカイサイサレマス",
    (("ナナジューニカイ", "シチジューニカイ"),),
)

# --- phonetic: geminates, moraic nasal, long vowels, devoicing (10) -------------------
_phon("切符を買って、はっきりと言った。", "キップオカッテハッキリトイッタ")
_phon(
    "みんなで新聞を読んだ関心事。",
    "ミンナデシンブンオヨンダカンシンジ",
    (("カンシンジ", "カンシンゴト"),),
)
_phon("コーヒーとケーキをどうぞ、ゆっくり。", "コーヒートケーキオドーゾユックリ")
_phon("白紙の設計図を素直に見つめた。", "ハクシノセッケーズオスナオニミツメタ")
_phon("ちょっと待って、そこはまっすぐだよ。", "チョットマッテソコワマッスグダヨ")
_phon("三年間、九分九厘まで来ていた。", "サンネンカンクブクリンマデキテイタ")
_phon("パンダとペンギンが並んでいる。", "パンダトペンギンガナランデイル")
_phon("教育を受けた父は、京都へ行った。", "キョーイクオウケタチチワキョートエイッタ")
_phon(
    "ざあざあ降る雨の中を歩いた。", "ザーザーフルアメノナカオアルイタ", (("ザーザー", "ザアザア"),)
)
_phon("きっかけは些細な一言だった。", "キッカケワササイナヒトコトダッタ")

#: The 12 ``OUT_OF_DOMAIN`` sentences of ``build_eval_set.py`` (in order).
OUT_OF_DOMAIN: tuple[str, ...] = tuple(t for t, _, _ in _OOD)
#: ``build_eval_set.py``'s ``PHONETIC`` after its own filter drops the Russian / English
#: placeholders (``"ессь"``, ``"father"``): 10 sentences, in order.
PHONETIC: tuple[str, ...] = tuple(t for t, _, _ in _PHON)

_FIXED_READINGS: dict[tuple[str, str], tuple[str, list[str]]] = {
    **{("out_of_domain", t): (r, a) for t, r, a in _OOD},
    **{("phonetic", t): (r, a) for t, r, a in _PHON},
}


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------
# in_domain selection (faithful port of build_eval_set.py::pick_in_domain)
# --------------------------------------------------------------------------------------


def pick_in_domain(
    metadata_tsv: str | Path,
    exclude_ids: set[str],
    *,
    count: int,
    seed: int,
    scan_limit: int = 2_000_000,
    exclude_texts: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically pick ``count`` held-out gol lines (one per speaker).

    Same rules as CuteTTS-jp: skip the TSV header; stop after ``scan_limit`` data rows;
    drop rows with < 5 columns, excluded utterance ids (``gol:{game}:{basename}``),
    generic speaker labels, text length outside 16..40 (after ``strip``), punctuation-only,
    markup, name placeholders, no kana/kanji, no lexical content, a normalized text key in
    ``exclude_texts`` and an unparsable duration. Candidates are sorted by
    ``sha256(f"{seed}:{utterance_id}")`` and the first line of each new speaker is taken.
    """
    excluded_texts = exclude_texts or set()
    generic = generic_speaker_ids()
    candidates: list[dict[str, Any]] = []
    csv.field_size_limit(10**9)
    with Path(metadata_tsv).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        next(reader, None)
        for i, row in enumerate(reader):
            if i >= scan_limit:
                break
            if len(row) < 5:
                continue
            game, speaker, text, file_path, duration = row[0], row[1], row[2], row[3], row[4]
            utterance_id = f"gol:{game}:{Path(file_path).name}"
            if utterance_id in exclude_ids or speaker in generic:
                continue
            text = text.strip()
            if not (16 <= len(text) <= 40):
                continue
            if is_punctuation_only(text) or contains_markup(text):
                continue
            if has_name_placeholder(text):
                continue
            if not KANA_KANJI_RE.search(text):
                continue
            if not has_lexical_content(text):
                continue
            if normalized_text_key(text) in excluded_texts:
                continue
            try:
                seconds = float(duration)
            except ValueError:
                continue
            candidates.append(
                {
                    "utterance_id": utterance_id,
                    "text": text,
                    "speaker_id": speaker,
                    "duration": seconds,
                }
            )

    def key(item: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}:{item['utterance_id']}".encode()).hexdigest()

    candidates.sort(key=key)
    seen: set[str] = set()
    picked: list[dict[str, Any]] = []
    for item in candidates:
        if item["speaker_id"] in seen:
            continue
        seen.add(item["speaker_id"])
        picked.append(item)
        if len(picked) >= count:
            break
    return picked


def load_train_manifest_keys(path: str | Path) -> tuple[set[str], set[str]]:
    """Utterance ids and normalized ``text_raw`` keys of a CuteTTS-jp JSONL manifest."""
    ids: set[str] = set()
    texts: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: invalid JSON line ({exc})") from exc
            ids.add(str(obj["utterance_id"]))
            texts.add(normalized_text_key(obj.get("text_raw") or ""))
    return ids, texts


def build_cutetts_v3_payload(
    gol_metadata_tsv: str | Path,
    train_manifest_jsonl: str | Path | None,
    *,
    count: int = CUTETTS_V3_COUNT,
    seed: int = CUTETTS_V3_SEED,
    scan_limit: int = CUTETTS_V3_SCAN_LIMIT,
) -> dict[str, Any]:
    """The eval set in CuteTTS-jp's own JSON format (what ``build_eval_set.py`` writes).

    The extra ``hojo_rebuild`` key records the inputs; CuteTTS-jp ignores unknown keys.
    """
    train_ids: set[str] = set()
    train_texts: set[str] = set()
    manifest_sha: str | None = None
    if train_manifest_jsonl is not None:
        train_ids, train_texts = load_train_manifest_keys(train_manifest_jsonl)
        manifest_sha = _file_sha256(Path(train_manifest_jsonl))
    in_domain = pick_in_domain(
        gol_metadata_tsv,
        train_ids,
        count=count,
        seed=seed,
        scan_limit=scan_limit,
        exclude_texts=train_texts,
    )
    if len(in_domain) < count:
        raise ValueError(
            f"候補が足りない（{len(in_domain)} / {count}）。scan_limit を増やすか count を下げること"
        )
    matches = manifest_sha is not None and (count, seed, scan_limit) == (
        CUTETTS_V3_COUNT,
        CUTETTS_V3_SEED,
        CUTETTS_V3_SCAN_LIMIT,
    )
    if manifest_sha is None:
        note = (
            "学習manifestを渡さずに作ったので、学習発話の除外をしていない。"
            "CuteTTS-jp の eval_set_v3.json とは一致しない（in_domain が別の文になる）。"
        )
    elif matches:
        note = (
            "CuteTTS-jp v3 と同じ引数・同じアルゴリズムで作った。gol の metadata.tsv と"
            "学習manifest（all_clustered.jsonl）が CuteTTS-jp のものと同一なときだけ v3 と一致する。"
            "元の eval_set_v3.json が見つかったら convert_cutetts_eval_json で差し替えること。"
        )
    else:
        note = "CuteTTS-jp v3 と異なる引数（count/seed/scan_limit）で作った。v3 とは一致しない。"
    return {
        "version": 2,
        "seed": seed,
        "created_for": "S0",
        "note": note,
        "subsets": {
            "in_domain": in_domain,
            "out_of_domain": [{"text": t} for t in OUT_OF_DOMAIN],
            "phonetic": [{"text": t} for t in PHONETIC],
        },
        "hojo_rebuild": {
            "count": count,
            "seed": seed,
            "scan_limit": scan_limit,
            "gol_metadata_sha256": _file_sha256(Path(gol_metadata_tsv)),
            "train_manifest_sha256": manifest_sha,
            "train_manifest_utterances": len(train_ids) if manifest_sha else None,
            "matches_cutetts_v3": bool(matches),
            "note_ja": note,
        },
    }


def build_cutetts_v3(
    gol_metadata_tsv: str | Path,
    train_manifest_jsonl: str | Path | None,
    *,
    count: int = CUTETTS_V3_COUNT,
    seed: int = CUTETTS_V3_SEED,
    scan_limit: int = CUTETTS_V3_SCAN_LIMIT,
) -> EvalSet:
    """Rebuild CuteTTS-jp's v3 eval set (see :func:`build_cutetts_v3_payload`).

    ``meta["matches_cutetts_v3"]`` is ``False`` when no training manifest is given or the
    arguments differ from v3; even when ``True`` it is identical only if the inputs are.
    """
    payload = build_cutetts_v3_payload(
        gol_metadata_tsv, train_manifest_jsonl, count=count, seed=seed, scan_limit=scan_limit
    )
    rebuild = payload["hojo_rebuild"]
    es = convert_cutetts_payload(payload, name="cutetts_jp_v3_rebuild")
    meta = {
        **es.meta,
        **{k: rebuild[k] for k in rebuild},
        "built_by": "hojo_jp.eval.sets.cutetts.build_cutetts_v3",
    }
    return EvalSet(
        name=es.name,
        version=es.version,
        items=es.items,
        description=es.description,
        license=es.license,
        meta=meta,
    )


# --------------------------------------------------------------------------------------
# converters
# --------------------------------------------------------------------------------------


def _convert_row(subset: str, index: int, row: Mapping[str, Any]) -> EvalItem:
    if subset not in SUBSET_CATEGORY:
        raise ValueError(f"unknown CuteTTS-jp subset {subset!r} (expected {list(SUBSET_CATEGORY)})")
    text = str(row["text"])
    item_id = f"{subset}-{index:03d}"
    if subset == "in_domain":
        meta: dict[str, Any] = {
            k: row[k] for k in ("utterance_id", "duration") if row.get(k) is not None
        }
        extra = {k: v for k, v in row.items() if k not in {"text", "speaker_id", *meta}}
        meta.update(extra)
        speaker = row.get("speaker_id")
        return EvalItem(
            id=item_id,
            text=text,
            category=SUBSET_CATEGORY[subset],
            subset=subset,
            speaker=str(speaker) if speaker is not None else None,
            source=_GOL_SOURCE,
            meta=meta,
        )
    known = _FIXED_READINGS.get((subset, text))
    reading, alts = known if known is not None else (None, [])
    return EvalItem(
        id=item_id,
        text=text,
        reading=reading,
        category=SUBSET_CATEGORY[subset],
        subset=subset,
        source=_FIXED_SOURCE,
        meta={"alternatives": list(alts)} if alts else {},
    )


def convert_cutetts_payload(
    payload: Mapping[str, Any],
    *,
    name: str = "cutetts_jp_v3",
    source_sha256: str | None = None,
) -> EvalSet:
    """Convert a CuteTTS-jp eval-set dict (``{"subsets": {...}}``) to an :class:`EvalSet`.

    Item ids are ``f"{subset}-{index:03d}"`` (CuteTTS-jp's row key ``(subset, index)``),
    subsets are kept, categories follow :data:`SUBSET_CATEGORY`. Fixed sentences get the
    hand-checked reading when the text matches exactly; gol lines get ``reading=None``.
    """
    subsets = payload.get("subsets")
    if not isinstance(subsets, Mapping):
        raise ValueError("CuteTTS-jp eval set needs a 'subsets' mapping")
    items: list[EvalItem] = []
    for subset, rows in subsets.items():
        for index, row in enumerate(rows):
            items.append(_convert_row(str(subset), index, row))
    version = payload.get("version")
    seed = payload.get("seed")
    return EvalSet(
        name=name,
        version=f"cutetts-v{version}-seed{seed}" if version is not None else "cutetts",
        items=tuple(items),
        description=(
            "CuteTTS-jp の評価set（in_domain / out_of_domain / phonetic）を Hojo の EvalSet に"
            "変換したもの。id は CuteTTS-jp の行キー (subset, index) と対応する。"
        ),
        license=(
            "in_domain: gol-dataset 由来（ライセンス記載なし。再配布しない）; "
            "out_of_domain / phonetic: CuteTTS-jp (Apache-2.0)"
        ),
        meta={
            "source_repo": CUTETTS_REPO,
            "source_sha256": source_sha256,
            "source_version": version,
            "source_seed": seed,
            "source_created_for": payload.get("created_for"),
            "source_note": payload.get("note"),
            "subset_counts": {str(k): len(v) for k, v in subsets.items()},
        },
    )


def convert_cutetts_eval_json(path: str | Path, *, name: str = "cutetts_jp_v3") -> EvalSet:
    """Convert CuteTTS-jp's ``eval_set_v3.json`` (or v1/v2 of the same format)."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    es = convert_cutetts_payload(payload, name=name, source_sha256=_file_sha256(path))
    return EvalSet(
        name=es.name,
        version=es.version,
        items=es.items,
        description=es.description,
        license=es.license,
        meta={**es.meta, "source_file": path.name},
    )


def build_cutetts_fixed_set() -> EvalSet:
    """The 22 Apache-2.0 fixed sentences (out_of_domain 12 + phonetic 10) with readings."""
    payload = {
        "subsets": {
            "out_of_domain": [{"text": t} for t in OUT_OF_DOMAIN],
            "phonetic": [{"text": t} for t in PHONETIC],
        }
    }
    es = convert_cutetts_payload(payload, name="cutetts_jp_fixed")
    return EvalSet(
        name="cutetts_jp_fixed",
        version="1",
        items=es.items,
        description=(
            "CuteTTS-jp scripts/build_eval_set.py の OUT_OF_DOMAIN 12 文と PHONETIC 10 文"
            "（ロシア語・英語の 2 つを除いた後）。読みは Hojo-TTS-Light-V2 で人手確認した発音形カタカナ。"
        ),
        license=(
            "Apache-2.0. Sentences: Copyright 2026 ayutaz, CuteTTS-jp "
            "(https://github.com/ayutaz/CuteTTS-jp, scripts/build_eval_set.py). "
            "Readings: Hojo-TTS-Light-V2 contributors, Apache-2.0."
        ),
        meta={
            "source_repo": CUTETTS_REPO,
            "source_file": "scripts/build_eval_set.py",
            "reading_convention": "発音形カタカナ（は→ワ、を→オ、へ→エ）、句読点なし、長音は「ー」",
        },
    )


def convert_asr_floor_items(
    path: str | Path,
    *,
    audio_prefix: str = "data/eval/asr_floor",
    name: str = "cutetts_jp_asr_floor",
) -> EvalSet:
    """Convert ``measure_asr_floor.py --build``'s ``items.json`` into an EvalSet.

    ``group`` plain/digit -> category normal/number (subset keeps the group), ids are
    ``f"{group}-{k:03d}"`` with ``k`` counted within the group in file order, and
    ``target_audio`` is ``f"{audio_prefix}/{wav}"`` (the human recording of the text).
    """
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows: Sequence[Mapping[str, Any]] = payload["items"]
    counters: dict[str, int] = {}
    items: list[EvalItem] = []
    for row_index, row in enumerate(rows):
        group = str(row.get("group"))
        if group not in ASR_FLOOR_GROUP_CATEGORY:
            raise ValueError(f"unknown ASR-floor group {group!r} (expected plain / digit)")
        k = counters.get(group, 0)
        counters[group] = k + 1
        wav = str(row["wav"])
        meta = {
            "row_index": row_index,
            "wav": wav,
            **{key: row[key] for key in ("game_id", "sample_rate", "seconds") if key in row},
        }
        items.append(
            EvalItem(
                id=f"{group}-{k:03d}",
                text=str(row["text"]).strip(),
                category=ASR_FLOOR_GROUP_CATEGORY[group],
                subset=group,
                source=_GOL_SOURCE,
                target_audio=f"{audio_prefix.rstrip('/')}/{wav}",
                meta=meta,
            )
        )
    return EvalSet(
        name=name,
        version=f"seed{payload.get('seed')}",
        items=tuple(items),
        description=(
            "CuteTTS-jp measure_asr_floor.py の標本（人間の実音声 + ゲームスクリプトの正解テキスト）。"
            "ASR の誤り床を測るためのもの。target_audio は標本ディレクトリ内の wav。"
        ),
        license="gol-dataset 由来（ライセンス記載なし。テキスト・音声とも再配布しない）",
        meta={
            "source_repo": CUTETTS_REPO,
            "source_script": "scripts/measure_asr_floor.py",
            "source_sha256": _file_sha256(path),
            "source_seed": payload.get("seed"),
            "group_counts": dict(counters),
        },
    )


# --------------------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="CuteTTS-jp 互換の評価setを作る（fixed / convert / rebuild / asr-floor）"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_fixed = sub.add_parser("fixed", help="Apache-2.0 の固定 22 文を書く")
    p_fixed.add_argument("--out", default="eval_sets/cutetts_jp_fixed/cutetts_jp_fixed.json")
    p_conv = sub.add_parser("convert", help="CuteTTS-jp の eval_set_v3.json を変換する")
    p_conv.add_argument("src")
    p_conv.add_argument("--out", default="data/eval/cutetts_jp_v3.json")
    p_build = sub.add_parser("rebuild", help="gol metadata.tsv から v3 を作り直す")
    p_build.add_argument("--gol-metadata", default="data/raw/gol/metadata.tsv")
    p_build.add_argument("--train-manifest", default=None)
    p_build.add_argument("--count", type=int, default=CUTETTS_V3_COUNT)
    p_build.add_argument("--seed", type=int, default=CUTETTS_V3_SEED)
    p_build.add_argument("--scan-limit", type=int, default=CUTETTS_V3_SCAN_LIMIT)
    p_build.add_argument("--out", default="data/eval/cutetts_jp_v3_rebuild.json")
    p_build.add_argument(
        "--cutetts-json-out",
        default=None,
        help="CuteTTS-jp 形式（evaluate_japanese_cer.py がそのまま読める）でも書く",
    )
    p_floor = sub.add_parser("asr-floor", help="measure_asr_floor.py の items.json を変換する")
    p_floor.add_argument("src")
    p_floor.add_argument("--audio-prefix", default="data/eval/asr_floor")
    p_floor.add_argument("--out", default="data/eval/cutetts_jp_asr_floor.json")
    args = parser.parse_args(argv)

    if args.cmd == "fixed":
        es = build_cutetts_fixed_set()
    elif args.cmd == "convert":
        es = convert_cutetts_eval_json(args.src)
    elif args.cmd == "rebuild":
        if args.cutetts_json_out:
            payload = build_cutetts_v3_payload(
                args.gol_metadata,
                args.train_manifest,
                count=args.count,
                seed=args.seed,
                scan_limit=args.scan_limit,
            )
            out = Path(args.cutetts_json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
        es = build_cutetts_v3(
            args.gol_metadata,
            args.train_manifest,
            count=args.count,
            seed=args.seed,
            scan_limit=args.scan_limit,
        )
    else:
        es = convert_asr_floor_items(args.src, audio_prefix=args.audio_prefix)
    save_eval_set(es, args.out)
    print(f"{args.out}: {len(es.items)} items, content_sha256={es.content_sha256()}")


if __name__ == "__main__":
    main()
