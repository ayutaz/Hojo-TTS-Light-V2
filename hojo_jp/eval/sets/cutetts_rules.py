# Portions copyright 2026 ayutaz (CuteTTS-jp), licensed under the Apache License, Version 2.0.
# Ported from https://github.com/ayutaz/CuteTTS-jp :
#   src/cutetts/training/text_rules.py (markup / name placeholder / punctuation-only /
#   generic speaker labels) and scripts/build_eval_set.py (has_lexical_content,
#   normalized_text_key). Behaviour is kept identical so that the in_domain selection of
#   CuteTTS-jp's v3 eval set can be reproduced; only typing and layout were changed.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
# except in compliance with the License. You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
"""Text filters used by CuteTTS-jp's eval-set builder (string-only, deterministic)."""

from __future__ import annotations

import hashlib
import re
import unicodedata

# --------------------------------------------------------------------------------------
# punctuation-only utterances (text_rules.is_punctuation_only)
# --------------------------------------------------------------------------------------

PUNCTUATION_CATEGORIES: frozenset[str] = frozenset({"P", "S", "Z", "C"})
NON_LEXICAL_CHARS: frozenset[str] = frozenset("っッーｰ々〻ゝゞヽヾ")


def is_punctuation_only(text: str, *, allow_non_lexical_kana: bool = True) -> bool:
    """``True`` if the text has no lexical character (``"……っ！？"``, ``"・・・"``, empty)."""
    stripped = text.strip()
    if not stripped:
        return True
    for char in stripped:
        if unicodedata.category(char)[0] in PUNCTUATION_CATEGORIES:
            continue
        if allow_non_lexical_kana and char in NON_LEXICAL_CHARS:
            continue
        return False
    return True


# --------------------------------------------------------------------------------------
# markup (text_rules.MARKUP_PATTERN / contains_markup)
# --------------------------------------------------------------------------------------

_ANGLE_TAG = r"</?[^<>\s]{1,32}>"
_BRACKET_CMD = r"\[[^\[\]\n]{0,64}\]"
_PERCENT_CODE = r"(?<!(?<!%)[0-9０-９])%(?:bd|[A-Za-z][0-9]*|[0-9]+)"
_DOLLAR_CODE = r"\$[A-Za-z_][A-Za-z0-9_]*(?::[^;\n]{0,64})?;"
_AT_RUBY = r"@ruby"

MARKUP_PATTERN: re.Pattern[str] = re.compile(
    "|".join((_BRACKET_CMD, _ANGLE_TAG, _AT_RUBY, _PERCENT_CODE, _DOLLAR_CODE))
)


def contains_markup(text: str) -> bool:
    return MARKUP_PATTERN.search(text) is not None


# --------------------------------------------------------------------------------------
# protagonist-name placeholders (text_rules.has_name_placeholder)
# --------------------------------------------------------------------------------------

NAME_PLACEHOLDER_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![0-9A-Za-z０-９])%bd(?![0-9A-Za-z])"
    r"|%name%"
    r"|\$\{\s*name\s*\}"
    r"|[＜<【]\s*主人公\s*[＞>】]"
)


def has_name_placeholder(text: str) -> bool:
    return NAME_PLACEHOLDER_PATTERN.search(text) is not None


# --------------------------------------------------------------------------------------
# generic speaker labels (text_rules.GENERIC_SPEAKER_LABELS / generic_speaker_ids)
# --------------------------------------------------------------------------------------

GENERIC_SPEAKER_LABELS: tuple[str, ...] = (
    "？？？",
    "???",
    "？",
    "？？",
    "全員",
    "一同",
    "二人",
    "三人",
    "男の子",
    "女の子",
    "男",
    "女",
    "男性",
    "女性",
    "少年",
    "少女",
    "青年",
    "老人",
    "母",
    "父",
    "母親",
    "父親",
    "兄",
    "姉",
    "弟",
    "妹",
    "モブ",
    "群衆",
    "村人",
    "町人",
    "店員",
    "店主",
    "兵士",
    "衛兵",
    "騎士",
    "医者",
    "看護師",
    "教師",
    "先生",
    "生徒",
    "学生",
    "客",
    "通行人",
    "アナウンス",
    "ナレーション",
    "ナレーター",
    "システム",
    "声",
    "謎の声",
    "男の声",
    "女の声",
    "男子生徒",
    "女子生徒",
    "男子",
    "女子",
    "子供",
    "その他",
    "不明",
    "なし",
    "一般人",
    "住民",
    "記者",
    "司会",
    "神父",
    "シスター",
    "メイド",
    "執事",
    "運転手",
    "警官",
    "刑事",
    "部下",
    "社員",
    "上司",
    "同僚",
    "女将",
    "主人",
    "奥さん",
    "おばさん",
    "おじさん",
    "おじいさん",
    "おばあさん",
    "男たち",
    "女たち",
    "人々",
    "観客",
    "生徒たち",
    "子供たち",
)


def gol_speaker_hash(label: str) -> str:
    """gol-dataset ``speaker`` column = upper-case first 32 hex digits of SHA-256(label)."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()[:32].upper()


def generic_speaker_ids() -> frozenset[str]:
    return frozenset(gol_speaker_hash(label) for label in GENERIC_SPEAKER_LABELS)


# --------------------------------------------------------------------------------------
# build_eval_set.py helpers
# --------------------------------------------------------------------------------------

_NON_LEXICAL_RE = re.compile(r"[\s、。「」『』・…‥！？!?,.\-―ー~〜\"'()（）]")
KANA_KANJI_RE = re.compile(r"[ぁ-んァ-ヶ一-龥]")


def has_lexical_content(text: str) -> bool:
    """Whether the sentence carries lexical content (judged from the text only, never CER).

    Rejects: < 8 chars after stripping punctuation, a char repeated 4+ times in a row,
    distinct-char ratio < 0.45, or no kanji / katakana at all.
    """
    stripped = _NON_LEXICAL_RE.sub("", text)
    if len(stripped) < 8:
        return False
    if re.search(r"(.)\1{3,}", stripped):
        return False
    if len(set(stripped)) / len(stripped) < 0.45:
        return False
    return bool(re.search(r"[ァ-ヶ一-龥]", stripped))


def normalized_text_key(text: str) -> str:
    """NFKC + punctuation removal; used to match the same line under another utterance id."""
    folded = unicodedata.normalize("NFKC", text)
    return _NON_LEXICAL_RE.sub("", folded)
