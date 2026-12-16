"""チェックポイントを Hugging Face Hub の **private** repo に上げる (リモートの Vast インスタンスで動かす)。

安全装置:
- 上げる前に必ず repo_info で private であることを確かめる。public なら何も上げずに終了コード 3。
- repo が無ければ private=True で作る (--create 指定時のみ)。作った直後にも private を再確認する。
- トークンは環境変数 HF_TOKEN から huggingface_hub が読む。表示・保存はしない。

使い方:
  python hf_private_upload.py --repo USER/hojo-v2-ckpt --folder checkpoints --revision exp012 [--create]
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

EXIT_NOT_PRIVATE = 3
EXIT_NO_TOKEN = 4


class NotPrivateError(RuntimeError):
    pass


def _is_not_found(exc: BaseException) -> bool:
    name = type(exc).__name__
    return name in ("RepositoryNotFoundError", "RevisionNotFoundError") or "404" in str(exc)


def ensure_private(api: Any, repo_id: str, repo_type: str = "model", create: bool = False) -> None:
    """repo が private であることを保証する。public なら NotPrivateError。"""
    try:
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    except Exception as e:  # noqa: BLE001 (huggingface_hub の例外型に依存しない)
        if not _is_not_found(e):
            raise
        if not create:
            raise NotPrivateError(
                f"repo {repo_id} が存在しません (--create で private として作成)"
            ) from None
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=False)
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if getattr(info, "private", None) is not True:
        raise NotPrivateError(
            f"repo {repo_id} は private ではありません。アップロードを中止しました"
        )


def upload(
    api: Any,
    repo_id: str,
    folder: str,
    *,
    repo_type: str = "model",
    revision: str | None = None,
    path_in_repo: str = "",
    allow_patterns: list[str] | None = None,
    create: bool = False,
) -> Any:
    ensure_private(api, repo_id, repo_type, create)
    if revision:
        api.create_branch(repo_id=repo_id, repo_type=repo_type, branch=revision, exist_ok=True)
    # 直前にもう一度確かめる (途中で public に変えられた場合の保険)
    ensure_private(api, repo_id, repo_type, create=False)
    return api.upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=folder,
        path_in_repo=path_in_repo or None,
        revision=revision,
        allow_patterns=allow_patterns,
        commit_message=f"ckpt sync from vast ({os.environ.get('CONTAINER_ID', 'unknown')})",
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--repo", required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    p.add_argument("--revision", help="ブランチ名 (実験 ID など)")
    p.add_argument("--path-in-repo", default="")
    p.add_argument("--include", action="append", help="allow_patterns (例: '*.pt')")
    p.add_argument("--create", action="store_true", help="repo が無ければ private で作る")
    a = p.parse_args(argv)
    if not os.environ.get("HF_TOKEN"):
        print("HF_TOKEN が設定されていません", file=sys.stderr)
        return EXIT_NO_TOKEN
    if not os.path.isdir(a.folder):
        print(f"フォルダがありません: {a.folder}", file=sys.stderr)
        return 1
    from huggingface_hub import HfApi  # リモートでのみ必要

    try:
        upload(
            HfApi(),
            a.repo,
            a.folder,
            repo_type=a.repo_type,
            revision=a.revision,
            path_in_repo=a.path_in_repo,
            allow_patterns=a.include,
            create=a.create,
        )
    except NotPrivateError as e:
        print(f"中止: {e}", file=sys.stderr)
        return EXIT_NOT_PRIVATE
    print(f"uploaded {a.folder} -> {a.repo}@{a.revision or 'main'} (private)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
