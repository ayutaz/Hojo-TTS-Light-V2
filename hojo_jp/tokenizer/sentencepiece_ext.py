"""Append new pieces to the Hojo SentencePiece model without changing existing ids.

Why the SentencePiece model and not ``tokenizer.add_tokens``: the official
``HojoSentencePieceTokenizer`` (``model/modeling/tokenizer.py``) is a slow HF tokenizer that
splits the text at HF added tokens and runs SentencePiece on every remaining chunk. Each chunk
gets SentencePiece's dummy prefix, so after an added token ``'`` becomes ``▁'`` and an extra
``▁`` appears before the next kana. Pieces appended to the SentencePiece model as
``USER_DEFINED`` are matched inside a single SentencePiece pass, so the surrounding text
tokenises exactly as before.

Layout of the extended model (published tokenizer):

- ids 0..16383: unchanged SentencePiece pieces
- id 16384: ``<|endofprompt|>`` (was an HF added token only; now also a USER_DEFINED piece so
  that the HF id and the SentencePiece id agree)
- ids 16385..: new pieces (USER_DEFINED)

The HF side files (``tokenizer_config.json``, ``special_tokens_map.json``, ``added_tokens.json``)
are copied unchanged, so ``HojoSentencePieceTokenizer.from_pretrained`` and
``model.tts.core.tokenization.build_tokenizer`` load the result as is.
"""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sentencepiece as spm
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

from hojo_jp.tokenizer.kana import missing_chars
from hojo_jp.tokenizer.reserved import ReservedTokenConfig, apply_reserved_tokens

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

EXTENSION_INFO_FILE = "hojo_jp_tokenizer_extension.json"
HF_SIDE_FILES = ("tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")

_USER_DEFINED = sp_pb2.ModelProto.SentencePiece.USER_DEFINED


@dataclass(frozen=True)
class ExtensionResult:
    """Result of :func:`extend_model_proto`."""

    proto: Any  # sentencepiece_model_pb2.ModelProto
    base_sp_size: int
    base_vocab_size: int
    added: dict[str, int]
    skipped: tuple[str, ...]

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.added)


@dataclass(frozen=True)
class TokenizerExtension:
    """What :func:`extend_tokenizer_dir` did (also saved as ``EXTENSION_INFO_FILE``)."""

    base_vocab_size: int
    vocab_size: int
    added: dict[str, int]
    reserved: dict[str, int] = field(default_factory=dict)
    format_version: int = 1


def load_model_proto(path: str | Path) -> Any:
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(Path(path).read_bytes())
    return proto


def _validate_piece(piece: str, hf_added: Mapping[str, int]) -> None:
    if not isinstance(piece, str) or not piece:
        raise ValueError("pieces must be non-empty strings")
    if unicodedata.normalize("NFKC", piece) != piece:
        raise ValueError(f"piece {piece!r} is changed by NFKC and would never be matched")
    if any(ch.isspace() for ch in piece) or "▁" in piece:
        raise ValueError(f"piece {piece!r} must not contain whitespace")
    if piece in hf_added:
        raise ValueError(f"piece {piece!r} is an HF added (special) token")


def extend_model_proto(
    proto: Any,
    pieces: Sequence[str],
    *,
    hf_added_tokens: Mapping[str, int],
) -> ExtensionResult:
    """Return a copy of ``proto`` with ``pieces`` appended as USER_DEFINED.

    ``hf_added_tokens`` are the HF added tokens that already occupy ids at the end of the
    vocabulary (``{"<|endofprompt|>": 16384}``). They must be contiguous after the
    SentencePiece pieces; they are inserted into the model first so their ids do not move.
    Pieces already in the vocabulary (or repeated) are skipped and reported in ``skipped``.
    """
    base_sp_size = len(proto.pieces)
    existing = {p.piece: i for i, p in enumerate(proto.pieces)}

    to_insert: list[str] = []
    expected = base_sp_size
    for token, token_id in sorted(hf_added_tokens.items(), key=lambda kv: kv[1]):
        if token_id < base_sp_size:
            if proto.pieces[token_id].piece != token:
                raise ValueError(f"HF token {token!r} id {token_id} clashes with the SP model")
            continue
        if token_id != expected:
            raise ValueError(
                f"HF added tokens must be contiguous after the SP pieces: "
                f"{token!r} has id {token_id}, expected {expected}"
            )
        to_insert.append(token)
        expected += 1
    base_vocab_size = expected

    ext = sp_pb2.ModelProto()
    ext.CopyFrom(proto)
    for token in to_insert:
        _append_user_defined(ext, token)
        existing[token] = len(ext.pieces) - 1

    added: dict[str, int] = {}
    skipped: list[str] = []
    for piece in pieces:
        _validate_piece(piece, hf_added_tokens)
        if piece in existing:
            skipped.append(piece)
            continue
        _append_user_defined(ext, piece)
        existing[piece] = added[piece] = len(ext.pieces) - 1
    return ExtensionResult(
        proto=ext,
        base_sp_size=base_sp_size,
        base_vocab_size=base_vocab_size,
        added=added,
        skipped=tuple(skipped),
    )


def _append_user_defined(proto: Any, piece: str) -> None:
    new = proto.pieces.add()
    new.piece = piece
    new.score = 0.0
    new.type = _USER_DEFINED


def _read_hf_added_tokens(tok_dir: Path, sp_size: int) -> dict[str, int]:
    """HF added tokens from ``added_tokens.json`` plus decoder entries past the SP pieces."""
    added: dict[str, int] = {}
    added_file = tok_dir / "added_tokens.json"
    if added_file.is_file():
        added.update(json.loads(added_file.read_text(encoding="utf-8")))
    config_file = tok_dir / "tokenizer_config.json"
    if config_file.is_file():
        config = json.loads(config_file.read_text(encoding="utf-8"))
        for key, value in (config.get("added_tokens_decoder") or {}).items():
            if int(key) >= sp_size:
                added[str(value["content"])] = int(key)
    return {k: int(v) for k, v in added.items()}


def _hf_decoder_ids(tok_dir: Path) -> set[int]:
    config_file = tok_dir / "tokenizer_config.json"
    if not config_file.is_file():
        return set()
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return {int(k) for k in (config.get("added_tokens_decoder") or {})}


def extend_tokenizer_dir(
    src_dir: str | Path,
    dst_dir: str | Path,
    pieces: Sequence[str] | None = None,
    *,
    reserved: ReservedTokenConfig | None = None,
) -> TokenizerExtension:
    """Write an extended copy of a Hojo ``tokenizer/`` directory to ``dst_dir``.

    ``pieces`` defaults to every kana (``kana.ALL_KANA``) that is not a single piece of the
    base model. ``reserved`` optionally renames the untrained reserved ids 6..14.
    """
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    if src == dst:
        raise ValueError("dst_dir must differ from src_dir")
    proto = load_model_proto(src / "tokenizer.model")
    base_sp = spm.SentencePieceProcessor(model_proto=proto.SerializeToString())
    hf_added = _read_hf_added_tokens(src, len(proto.pieces))

    reserved_map: dict[str, int] = {}
    if reserved is not None and reserved.enabled:
        clash = _hf_decoder_ids(src).intersection(reserved.assignments)
        if clash:
            raise ValueError(f"reserved ids {sorted(clash)} are HF added tokens")
        reserved_map = apply_reserved_tokens(proto, reserved)

    if pieces is None:
        pieces = missing_chars(base_sp)
    result = extend_model_proto(proto, list(pieces), hf_added_tokens=hf_added)

    sp = spm.SentencePieceProcessor(model_proto=result.proto.SerializeToString())
    for piece, token_id in result.added.items():
        if sp.piece_to_id(piece) != token_id:  # pragma: no cover - SentencePiece invariant
            raise RuntimeError(f"{piece!r} did not get id {token_id}")

    info = TokenizerExtension(
        base_vocab_size=result.base_vocab_size,
        vocab_size=result.vocab_size,
        added=dict(result.added),
        reserved=reserved_map,
    )
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "tokenizer.model").write_bytes(result.proto.SerializeToString())
    for name in HF_SIDE_FILES:
        if (src / name).is_file():
            (dst / name).write_bytes((src / name).read_bytes())  # follows HF-cache symlinks
    (dst / EXTENSION_INFO_FILE).write_text(
        json.dumps(asdict(info), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return info


def load_extension_info(tok_dir: str | Path) -> TokenizerExtension:
    payload = json.loads((Path(tok_dir) / EXTENSION_INFO_FILE).read_text(encoding="utf-8"))
    return TokenizerExtension(
        base_vocab_size=int(payload["base_vocab_size"]),
        vocab_size=int(payload["vocab_size"]),
        added={str(k): int(v) for k, v in payload["added"].items()},
        reserved={str(k): int(v) for k, v in payload.get("reserved", {}).items()},
        format_version=int(payload.get("format_version", 1)),
    )


def load_hf_tokenizer(tok_dir: str | Path) -> PreTrainedTokenizer:
    """Load with the official ``HojoSentencePieceTokenizer`` (needs the repo root on sys.path)."""
    from model.modeling.tokenizer import HojoSentencePieceTokenizer

    tokenizer: PreTrainedTokenizer = HojoSentencePieceTokenizer.from_pretrained(str(tok_dir))
    return tokenizer
