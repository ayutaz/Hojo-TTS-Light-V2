"""HTTP Range fetcher / seekable range file. No network: the HTTP session is faked."""

from __future__ import annotations

import io
import os
import zipfile
from typing import Any

import pytest

from hojo_jp.data.sources.base import SourceError
from hojo_jp.data.sources.http import (
    BytesFetcher,
    HttpRangeFetcher,
    RangeFile,
    hf_resolve_url,
)

SECRET = "hf_SECRET_TOKEN_123"


class FakeResponse:
    def __init__(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
        self.status_code = status
        self.content = body
        self.headers = headers or {}
        self.raw = io.BytesIO(body)

    def close(self) -> None:
        pass


class FakeSession:
    """Serves ``blob`` with Range support and records the requests."""

    def __init__(self, blob: bytes, fail_first: int = 0, status: int | None = None) -> None:
        self.blob = blob
        self.calls: list[dict[str, Any]] = []
        self.fail_first = fail_first
        self.status = status

    def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, "headers": dict(headers), **kwargs})
        if self.fail_first > 0:
            self.fail_first -= 1
            return FakeResponse(503, b"")
        if self.status is not None:
            return FakeResponse(self.status, b"denied")
        rng = headers.get("Range")
        if rng is None:
            return FakeResponse(200, self.blob)
        start_s, end_s = rng.removeprefix("bytes=").split("-")
        start, end = int(start_s), int(end_s)
        body = self.blob[start : end + 1]
        total = len(self.blob)
        return FakeResponse(
            206, body, {"Content-Range": f"bytes {start}-{start + len(body) - 1}/{total}"}
        )


def test_hf_resolve_url_quotes_path() -> None:
    url = hf_resolve_url("midralab/gol-dataset", "AB#C.tar")
    assert url == "https://huggingface.co/datasets/midralab/gol-dataset/resolve/main/AB%23C.tar"


def test_fetch_sends_range_and_auth() -> None:
    session = FakeSession(bytes(range(256)) * 4)
    fetcher = HttpRangeFetcher(token=SECRET, session=session, sleep=lambda s: None)
    assert fetcher.fetch("https://x/f", 10, 20) == bytes(range(10, 20))
    call = session.calls[0]
    assert call["headers"]["Range"] == "bytes=10-19"
    assert call["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert fetcher.stats.requests == 1 and fetcher.stats.bytes == 10


def test_size_from_content_range() -> None:
    fetcher = HttpRangeFetcher(token=None, session=FakeSession(b"x" * 1234), sleep=lambda s: None)
    assert fetcher.size("https://x/f") == 1234


def test_retries_transient_errors() -> None:
    session = FakeSession(b"abcdef", fail_first=2)
    fetcher = HttpRangeFetcher(token=None, session=session, sleep=lambda s: None, max_retries=3)
    assert fetcher.fetch("https://x/f", 0, 3) == b"abc"
    assert len(session.calls) == 3


def test_token_never_in_errors_or_repr() -> None:
    session = FakeSession(b"abc", status=403)
    fetcher = HttpRangeFetcher(token=SECRET, session=session, sleep=lambda s: None)
    assert SECRET not in repr(fetcher)
    with pytest.raises(SourceError) as info:
        fetcher.fetch("https://x/f", 0, 2)
    assert "403" in str(info.value)
    assert SECRET not in str(info.value)


def test_short_body_is_an_error() -> None:
    class Short(FakeSession):
        def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> FakeResponse:
            return FakeResponse(206, b"ab", {"Content-Range": "bytes 0-1/10"})

    fetcher = HttpRangeFetcher(token=None, session=Short(b""), sleep=lambda s: None, max_retries=0)
    with pytest.raises(SourceError):
        fetcher.fetch("https://x/f", 0, 5)


def test_server_ignoring_range_is_an_error() -> None:
    class NoRange(FakeSession):
        def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> FakeResponse:
            return FakeResponse(200, b"0123456789")

    fetcher = HttpRangeFetcher(token=None, session=NoRange(b""), sleep=lambda s: None)
    with pytest.raises(SourceError):
        fetcher.fetch("https://x/f", 2, 5)


def test_range_file_reads_zip_central_directory_lazily() -> None:
    buf = io.BytesIO()
    payloads = {i: os.urandom(50_000) for i in range(20)}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for i, payload in payloads.items():
            zf.writestr(f"d/{i:03d}.bin", payload)
    blob = buf.getvalue()
    fetcher = BytesFetcher({"mem://a.zip": blob})
    with RangeFile(fetcher, "mem://a.zip", block_size=4096) as rf:
        with zipfile.ZipFile(rf) as zf:
            assert len(zf.namelist()) == 20
            listed = fetcher.stats.bytes
            assert zf.read("d/007.bin") == payloads[7]
    # Listing only touches the tail of the archive.
    assert listed < len(blob) // 4


def test_range_file_seek_and_read() -> None:
    fetcher = BytesFetcher({"mem://b": bytes(range(100))})
    rf = RangeFile(fetcher, "mem://b", block_size=16)
    rf.seek(90)
    assert rf.read() == bytes(range(90, 100))
    rf.seek(-5, io.SEEK_END)
    assert rf.read(2) == bytes([95, 96])
    assert rf.tell() == 97
    rf.seek(3)
    assert rf.read(4) == bytes([3, 4, 5, 6])


class RedirectingSession(FakeSession):
    """HF resolve URL answers 302 to a signed CDN URL; the CDN serves the bytes."""

    def __init__(self, blob: bytes) -> None:
        super().__init__(blob)
        self.hf_hits = 0
        self.expired = False

    def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> FakeResponse:
        if url.startswith("https://huggingface.co/"):
            self.calls.append({"url": url, "headers": dict(headers), **kwargs})
            self.hf_hits += 1
            assert kwargs.get("allow_redirects") is False
            return FakeResponse(302, b"", {"Location": f"https://cdn.example/f?sig={self.hf_hits}"})
        assert "Authorization" not in headers  # never leak the token to the CDN
        if self.expired and url.endswith("sig=1"):
            self.calls.append({"url": url, "headers": dict(headers), **kwargs})
            return FakeResponse(403, b"expired")
        return super().get(url, headers, **kwargs)


def test_redirect_target_is_cached() -> None:
    session = RedirectingSession(bytes(range(200)))
    fetcher = HttpRangeFetcher(token=SECRET, session=session, sleep=lambda s: None)
    url = hf_resolve_url("midralab/gol-dataset", "x.tar")
    assert fetcher.fetch(url, 0, 4) == bytes([0, 1, 2, 3])
    assert fetcher.fetch(url, 10, 12) == bytes([10, 11])
    assert fetcher.size(url) == 200
    assert session.hf_hits == 1
    assert session.calls[0]["headers"]["Authorization"] == f"Bearer {SECRET}"
    assert "sig=" not in repr(fetcher)


def test_expired_redirect_is_resolved_again() -> None:
    session = RedirectingSession(bytes(range(200)))
    fetcher = HttpRangeFetcher(token=SECRET, session=session, sleep=lambda s: None)
    url = hf_resolve_url("midralab/gol-dataset", "x.tar")
    fetcher.fetch(url, 0, 4)
    session.expired = True
    assert fetcher.fetch(url, 4, 8) == bytes([4, 5, 6, 7])
    assert session.hf_hits == 2


def test_redirect_cache_expires_by_time() -> None:
    now = [0.0]
    session = RedirectingSession(bytes(range(50)))
    fetcher = HttpRangeFetcher(
        token=None, session=session, sleep=lambda s: None, clock=lambda: now[0], redirect_ttl=60.0
    )
    url = hf_resolve_url("a/b", "c.tar")
    fetcher.fetch(url, 0, 1)
    now[0] = 61.0
    fetcher.fetch(url, 0, 1)
    assert session.hf_hits == 2


# --------------------------------------------------------------------------- resumable stream


class _BreakingRaw(io.RawIOBase):
    """Serves ``body`` and raises after ``break_after`` bytes (like urllib3 IncompleteRead)."""

    def __init__(self, body: bytes, break_after: int | None) -> None:
        self._body = body
        self._pos = 0
        self._break_after = break_after
        self.decode_content = False

    def readable(self) -> bool:
        return True

    def read(self, n: int = -1) -> bytes:  # type: ignore[override]
        if self._break_after is not None and self._pos >= self._break_after:
            raise ConnectionError("IncompleteRead")
        end = len(self._body) if n < 0 else self._pos + n
        if self._break_after is not None:
            end = min(end, self._break_after)
        out = self._body[self._pos : end]
        self._pos += len(out)
        return out


class BreakingSession:
    """Streaming GETs that break every ``every`` bytes; honours ``Range: bytes=N-``."""

    def __init__(self, blob: bytes, every: int, ignore_range: bool = False) -> None:
        self.blob = blob
        self.every = every
        self.ignore_range = ignore_range
        self.ranges: list[str | None] = []

    def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> FakeResponse:
        rng = headers.get("Range")
        self.ranges.append(rng)
        start = 0
        status = 200
        if rng is not None and not self.ignore_range:
            start = int(rng.removeprefix("bytes=").split("-")[0])
            status = 206
        body = self.blob[start:]
        response = FakeResponse(status, body)
        breaks = self.every if len(body) > self.every else None
        response.raw = _BreakingRaw(body, breaks)  # type: ignore[assignment]
        return response


def _fetcher(session: Any) -> HttpRangeFetcher:
    return HttpRangeFetcher(token="", session=session, sleep=lambda _s: None, backoff=0.0)


def test_open_stream_resumes_after_broken_connection() -> None:
    blob = os.urandom(10_000)
    session = BreakingSession(blob, every=3_000)
    stream = _fetcher(session).open_stream("https://example.com/a.tar")
    assert stream.read() == blob
    assert session.ranges[0] is None
    assert session.ranges[1:] == ["bytes=3000-", "bytes=6000-", "bytes=9000-"]


def test_open_stream_small_reads_keep_position() -> None:
    blob = os.urandom(5_000)
    session = BreakingSession(blob, every=1_234)
    stream = _fetcher(session).open_stream("https://example.com/a.tar")
    out = bytearray()
    while chunk := stream.read(97):
        out += chunk
    assert bytes(out) == blob


def test_open_stream_gives_up_after_max_reopens() -> None:
    session = BreakingSession(os.urandom(10_000), every=1_000)
    stream = _fetcher(session).open_stream("https://example.com/a.tar", max_reopens=2)
    with pytest.raises(SourceError, match="broke 3 times"):
        stream.read()


def test_open_stream_refuses_resume_without_range_support() -> None:
    session = BreakingSession(os.urandom(10_000), every=3_000, ignore_range=True)
    stream = _fetcher(session).open_stream("https://example.com/a.tar")
    with pytest.raises(SourceError, match="ignored the Range header"):
        stream.read()


def test_open_stream_tarfile_roundtrip() -> None:
    import tarfile

    buf = io.BytesIO()
    payloads = {f"f{i}.bin": os.urandom(2_000 + i) for i in range(5)}
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in payloads.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    session = BreakingSession(buf.getvalue(), every=4_321)
    stream = _fetcher(session).open_stream("https://example.com/a.tar")
    got = {}
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for member in tar:
            f = tar.extractfile(member)
            assert f is not None
            got[member.name] = f.read()
    assert got == payloads
