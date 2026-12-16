"""外部コマンド呼び出しを一か所に集める。テストでは FakeRunner に差し替える。"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import IO, Protocol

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
    nbytes: int = 0
    """stream で受け側へ渡したバイト数 (run では 0)。"""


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

    def stream(
        self,
        src: list[str],
        dst: list[str],
        *,
        strip_until: bytes | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> Result:
        """`src | dst` を実行する。strip_until があれば src の出力のうち、その目印の行までを捨てる。"""
        ...


_MAX_PREAMBLE = 64 * 1024


def copy_stream(
    src: IO[bytes], dst: IO[bytes], strip_until: bytes | None = None, chunk: int = 1 << 20
) -> int:
    """src を dst へ写す。strip_until があれば `<目印>\n` までを捨てる (Vast の SSH の案内文対策)。

    目印が出ないまま終わる、または 64KiB を超えても出ないときは ValueError。写したバイト数を返す。
    """
    total = 0
    buf = b""
    pending = strip_until is not None
    mark = (strip_until or b"") + b"\n"
    while True:
        data = src.read(chunk)
        if not data:
            break
        if pending:
            buf += data
            i = buf.find(mark)
            if i < 0:
                if len(buf) > _MAX_PREAMBLE:
                    raise ValueError("リモートの出力に開始の目印がありません (案内文が長すぎる?)")
                continue
            data, buf, pending = buf[i + len(mark) :], b"", False
            if not data:
                continue
        dst.write(data)
        total += len(data)
    if pending:
        raise ValueError("リモートの出力に開始の目印がありません (リモート側が失敗した?)")
    return total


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

    def stream(
        self,
        src: list[str],
        dst: list[str],
        *,
        strip_until: bytes | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> Result:
        assert_no_secret_in_argv(src)
        assert_no_secret_in_argv(dst)
        if self.verbose:
            print(f"$ {redact(fmt_argv(src))} | {redact(fmt_argv(dst))}", file=sys.stderr)
        try:
            p1 = subprocess.Popen(src, stdout=subprocess.PIPE)
        except FileNotFoundError as e:
            raise CommandError(src, 127, f"コマンドが見つかりません: {src[0]}") from e
        try:
            p2 = subprocess.Popen(dst, stdin=subprocess.PIPE)
        except FileNotFoundError as e:
            p1.kill()
            p1.wait()
            raise CommandError(dst, 127, f"コマンドが見つかりません: {dst[0]}") from e
        assert p1.stdout is not None and p2.stdin is not None
        problem = ""
        nbytes = 0
        try:
            nbytes = copy_stream(p1.stdout, p2.stdin, strip_until)
        except ValueError as e:
            problem = str(e)
        except BrokenPipeError:
            problem = "受け側が途中で終了しました"
        finally:
            try:
                p2.stdin.close()
            except BrokenPipeError:
                pass
            if problem:
                p1.kill()
        try:
            rc2 = p2.wait(timeout=timeout)
            rc1 = p1.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p1.kill()
            p2.kill()
            raise CommandError(src + ["|"] + dst, 124, "タイムアウト") from None
        if problem and rc1 == 0:
            rc1 = 1
        rc = next((r for r in (rc1, rc2) if r != 0), 0)
        if check and rc != 0:
            raise CommandError(src + ["|"] + dst, rc, problem)
        return Result(rc, "", problem, nbytes)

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
    streams: list[tuple[list[str], list[str], bytes | None]] = field(default_factory=list)

    def stream(
        self,
        src: list[str],
        dst: list[str],
        *,
        strip_until: bytes | None = None,
        check: bool = True,
        timeout: float | None = None,
    ) -> Result:
        assert_no_secret_in_argv(src)
        assert_no_secret_in_argv(dst)
        self.streams.append((list(src), list(dst), strip_until))
        for prefix, res in self.responses:
            if _contains_seq(src, prefix) or _contains_seq(dst, prefix):
                if check and res.returncode != 0:
                    raise CommandError(src + ["|"] + dst, res.returncode, res.stderr)
                return res
        return Result(0, "", "")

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
