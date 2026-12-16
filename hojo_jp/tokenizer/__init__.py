"""Japanese extension of the Hojo-TTS-Light V2 tokenizer and text embedding.

See docs/architecture/tokenizer.md.
"""

from hojo_jp.tokenizer.embedding_init import (
    InitStrategy,
    RowInit,
    extend_embedding_matrix,
    initialize_new_rows,
)
from hojo_jp.tokenizer.kana import (
    ALL_KANA,
    HIRAGANA,
    KATAKANA,
    CharCoverage,
    audit_chars,
    missing_chars,
    related_candidates,
)
from hojo_jp.tokenizer.reserved import (
    RESERVED_TOKEN_IDS,
    ReservedTokenConfig,
    apply_reserved_tokens,
)
from hojo_jp.tokenizer.sentencepiece_ext import (
    EXTENSION_INFO_FILE,
    ExtensionResult,
    TokenizerExtension,
    extend_model_proto,
    extend_tokenizer_dir,
    load_extension_info,
    load_hf_tokenizer,
    load_model_proto,
)

__all__ = [
    "ALL_KANA",
    "EXTENSION_INFO_FILE",
    "HIRAGANA",
    "KATAKANA",
    "RESERVED_TOKEN_IDS",
    "CharCoverage",
    "ExtensionResult",
    "InitStrategy",
    "ReservedTokenConfig",
    "RowInit",
    "TokenizerExtension",
    "apply_reserved_tokens",
    "audit_chars",
    "extend_embedding_matrix",
    "extend_model_proto",
    "extend_tokenizer_dir",
    "initialize_new_rows",
    "load_extension_info",
    "load_hf_tokenizer",
    "load_model_proto",
    "missing_chars",
    "related_candidates",
]
