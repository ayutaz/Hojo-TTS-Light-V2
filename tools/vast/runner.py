"""外部コマンド呼び出しを一か所に集める。テストでは FakeRunner に差し替える。"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

from tools.vast.redact import assert_no_secret_in_argv, redact


class CommandError(RuntimeError):
    def __init__(self, argv: list[str], returncode: int, stderr: str) -> None:
        self.argv = argv
        self.returncode = returncode
        self.stderr = redact(stderr)
        super().__init__(
            f"コマンド失敗 (exit {returncode}): {redact(fmt_argv(argv))}\n{self.stderr.strip()}"
        )


@dataclass
class Result:
    returncode: int
    stdout: str
    stderr: str


def fmt_argv(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


class Runner(Protocol):
    def run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        check: bool = True,
        capture: bool = True,
        timeout: float | None = None,
    ) -> Result: ...

    def get_json(self, url: str, *, timeout: float = 30.0) -> object:
        """認証不要の公開 API 用 GET。Authorization ヘッダは付けない。"""
        ...


@dataclass
class SubprocessRunner:
    """本物の subprocess 実行。秘密が引数に入っていれば実行前に止める。"""

    verbose: bool = False

    def run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        check: bool = True,
        capture: bool = True,
        timeout: float | None = None,
    ) -> Result:
        assert_no_secret_in_argv(argv)
        if self.verbose:
            print(f"$ {redact(fmt_argv(argv))}", file=sys.stderr)
        try:
            cp = subprocess.run(
                argv,
                input=input_text,
                text=True,
                capture_output=capture,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as e:
            raise CommandError(argv, 127, f"コマンドが見つかりません: {argv[0]}") from e
        res = Result(cp.returncode, redact(cp.stdout or ""), redact(cp.stderr or ""))
        if check and cp.returncode != 0:
            raise CommandError(argv, cp.returncode, res.stderr or res.stdout)
        return res

    def get_json(self, url: str, *, timeout: float = 30.0) -> object:
        if self.verbose:
            print(f"GET {redact(url[:200])}", file=sys.stderr)
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "hojo-vast/0.1"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (固定の https URL)
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            raise CommandError(["GET", url[:120]], e.code, f"HTTP {e.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise CommandError(["GET", url[:120]], 1, type(e).__name__) from None


@dataclass
class FakeRunner:
    """テスト用。呼び出しを記録し、引数の先頭一致で応答を返す。"""

    responses: list[tuple[list[str], Result]] = field(default_factory=list)
    calls: list[list[str]] = field(default_factory=list)
    inputs: list[str | None] = field(default_factory=list)
    http: dict[str, object] = field(default_factory=dict)  # URL の部分文字列 -> JSON
    urls: list[str] = field(default_factory=list)

    def get_json(self, url: str, *, timeout: float = 30.0) -> object:
        self.urls.append(url)
        for frag, data in self.http.items():
            if frag in url:
                return data
        return {"offers": []}

    def add(
        self, prefix: list[str], stdout: str = "", returncode: int = 0, stderr: str = ""
    ) -> None:
        self.responses.append((prefix, Result(returncode, stdout, stderr)))

    def run(
        self,
        argv: list[str],
        *,
        input_text: str | None = None,
        check: bool = True,
        capture: bool = True,
        timeout: float | None = None,
    ) -> Result:
        assert_no_secret_in_argv(argv)
        self.calls.append(list(argv))
        self.inputs.append(input_text)
        for prefix, res in self.responses:
            if _contains_seq(argv, prefix):
                if check and res.returncode != 0:
                    raise CommandError(argv, res.returncode, res.stderr)
                return res
        return Result(0, "", "")


def _contains_seq(argv: list[str], seq: list[str]) -> bool:
    n = len(seq)
    return any(argv[i : i + n] == seq for i in range(len(argv) - n + 1))
