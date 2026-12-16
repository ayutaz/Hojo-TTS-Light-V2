"""Vast.ai GPU インスタンスを Mac から安全に管理する CLI (`python -m tools.vast`).

方針:
- 課金操作 (create / destroy / stop / extend) は既定で dry-run。`--yes` で初めて実行する。
- 外部コマンド (vastai / ssh / rsync / git) は `runner.Runner` 一か所から呼ぶ。
- API キー・トークンはコマンドライン・ログ・台帳に一切載せない (`redact` を参照)。
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
