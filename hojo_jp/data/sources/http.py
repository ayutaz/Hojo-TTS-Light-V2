"""HTTP Range access to Hugging Face files (and local/in-memory stand-ins for tests).

* :class:`HttpRangeFetcher` sends ``Range`` requests to HF ``resolve`` URLs with the
  user's token. The token is kept out of ``repr``, logs and error messages, and the
  signed CDN URL that HF redirects to is never logged either. The redirect target is
  cached for a few minutes (measured: following the redirect on every request costs
  ~0.8 s per request, which makes header scans of 10k-member tars take hours); the
  token is only sent to the HF host, never to the CDN.
* :class:`RangeFile` wraps a fetcher as a seekable read-only file with a small block
  cache, so :mod:`zipfile` (central directory first) and ``pyarrow.parquet`` (footer
  first, then row groups) read only the bytes they need.
"""

from __future__ import annotations

import io
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Protocol, cast
from urllib.parse import quote, urljoin, urlsplit

from loguru import logger

from hojo_jp.data.sources.base import SourceError

HF_ENDPOINT = "https://huggingface.co"
_TRANSIENT = frozenset({408, 425, 429, 500, 502, 503, 504})


def hf_resolve_url(
    repo_id: str, filename: str, *, revision: str = "main", repo_type: str = "dataset"
) -> str:
    """``https://huggingface.co/datasets/<repo>/resolve/<rev>/<path>`` (path quoted)."""
    prefix = {"dataset": "datasets/", "model": "", "space": "spaces/"}[repo_type]
    return (
        f"{HF_ENDPOINT}/{prefix}{repo_id}/resolve/{quote(revision, safe='')}/"
        f"{quote(filename, safe='/')}"
    )


@dataclass
class FetchStats:
    requests: int = 0
    bytes: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, nbytes: int, requests: int = 1) -> None:
        """Thread-safe update (adapters scan tar regions from several threads)."""
        with self._lock:
            self.requests += requests
            self.bytes += nbytes


class RangeFetcher(Protocol):
    """Byte-range access to remote (or local) files. ``end`` is exclusive."""

    stats: FetchStats

    def size(self, url: str) -> int: ...

    def fetch(self, url: str, start: int, end: int) -> bytes: ...

    def open_stream(self, url: str) -> IO[bytes]: ...


class _Session(Protocol):
    def get(self, url: str, headers: dict[str, str], **kwargs: Any) -> Any: ...


def _default_token() -> str | None:
    from huggingface_hub import get_token

    return get_token()


class HttpRangeFetcher:
    """Range GETs with retries. ``token=None`` means "look up the HF token"; pass
    ``token=""`` for anonymous access."""

    def __init__(
        self,
        token: str | None = None,
        *,
        session: _Session | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        redirect_ttl: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if session is None:
            import requests
            from requests.adapters import HTTPAdapter

            http = requests.Session()
            # Room for the threads of a parallel tar scan (the default pool keeps 10).
            http.mount("https://", HTTPAdapter(pool_connections=16, pool_maxsize=64))
            session = cast(_Session, http)
        self._session: _Session = session
        self._token = _default_token() if token is None else token
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self.redirect_ttl = redirect_ttl
        self._clock = clock
        self._redirects: dict[str, tuple[str, float]] = {}
        self.stats = FetchStats()

    def __repr__(self) -> str:
        auth = "token=***" if self._token else "anonymous"
        return f"HttpRangeFetcher({auth}, requests={self.stats.requests})"

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = dict(extra or {})
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _cached_target(self, url: str) -> str | None:
        cached = self._redirects.get(url)
        if cached is None:
            return None
        if self._clock() - cached[1] >= self.redirect_ttl:
            del self._redirects[url]
            return None
        return cached[0]

    def _request(self, url: str, headers: dict[str, str], stream: bool) -> Any:
        """One GET. Uses the cached CDN target if any; otherwise asks HF with the token
        and, on a cross-host redirect, remembers the target and follows it without
        the token."""
        target = self._cached_target(url)
        if target is not None:
            return self._session.get(
                target,
                headers=dict(headers),
                timeout=self.timeout,
                stream=stream,
                allow_redirects=True,
            )
        response = self._session.get(
            url,
            headers=self._headers(headers),
            timeout=self.timeout,
            stream=stream,
            allow_redirects=False,
        )
        location = response.headers.get("Location")
        if int(response.status_code) not in (301, 302, 303, 307, 308) or not location:
            return response
        response.close()
        target = urljoin(url, location)
        if urlsplit(target).netloc == urlsplit(url).netloc:
            # Same-host redirect (renamed repo, resolve-cache): keep the token.
            return self._session.get(
                target,
                headers=self._headers(headers),
                timeout=self.timeout,
                stream=stream,
                allow_redirects=True,
            )
        if self.redirect_ttl > 0:
            self._redirects[url] = (target, self._clock())
        return self._session.get(
            target, headers=dict(headers), timeout=self.timeout, stream=stream, allow_redirects=True
        )

    def _get(self, url: str, headers: dict[str, str], *, stream: bool = False) -> Any:
        """GET with retries. ``headers`` must not contain Authorization."""
        last = ""
        for attempt in range(self.max_retries + 1):
            had_target = url in self._redirects
            try:
                response = self._request(url, headers, stream)
            except Exception as error:  # connection reset, timeout ...
                last = type(error).__name__
            else:
                status = int(response.status_code)
                if status in (200, 206):
                    return response
                response.close()
                last = f"HTTP {status}"
                if had_target and status in (400, 401, 403, 404, 410):
                    self._redirects.pop(url, None)  # signed URL expired: resolve again
                    continue
                if status not in _TRANSIENT:
                    break
            if attempt < self.max_retries:
                delay = self.backoff * (2**attempt)
                logger.warning(f"retry {attempt + 1}/{self.max_retries} for {url}: {last}")
                self._sleep(delay)
        raise SourceError(f"GET {url} failed: {last}")

    def size(self, url: str) -> int:
        response = self._get(url, {"Range": "bytes=0-0"})
        content_range = response.headers.get("Content-Range", "")
        response.close()
        if "/" not in content_range:
            raise SourceError(f"no Content-Range for {url}; Range requests unsupported?")
        return int(content_range.rsplit("/", 1)[1])

    def fetch(self, url: str, start: int, end: int) -> bytes:
        if end <= start:
            return b""
        want = end - start
        last = ""
        for attempt in range(self.max_retries + 1):
            response = self._get(url, {"Range": f"bytes={start}-{end - 1}"})
            if int(response.status_code) != 206:
                raise SourceError(f"GET {url}: server ignored the Range header")
            body = bytes(response.content)
            self.stats.add(len(body))
            if len(body) == want:
                return body
            last = f"short read {len(body)}/{want} bytes"
            if attempt < self.max_retries:
                self._sleep(self.backoff * (2**attempt))
        raise SourceError(f"GET {url} [{start}, {end}): {last}")

    def open_stream(self, url: str, *, max_reopens: int = 50) -> IO[bytes]:
        """Whole-file streaming GET (for sequential tar reading).

        The HF CDN drops a streaming GET when the reader is slow (the pipeline processes
        a shard between reads): ``IncompleteRead`` after 50-200 MB (2026-12-16, Emilia-YODAS
        EN). The returned stream reopens the file with ``Range: bytes=<pos>-`` and
        continues, up to ``max_reopens`` times.
        """
        response = self._get(url, {}, stream=True)
        self.stats.add(0)
        raw = ResumableStream(self, url, response, max_reopens=max_reopens)
        return cast(IO[bytes], io.BufferedReader(raw, buffer_size=1 << 20))

    def _reopen_at(self, url: str, pos: int) -> Any:
        response = self._get(url, {"Range": f"bytes={pos}-"}, stream=True)
        if int(response.status_code) != 206:
            response.close()
            raise SourceError(f"GET {url}: server ignored the Range header on resume")
        return response


class ResumableStream(io.RawIOBase):
    """Sequential reader over a streaming GET that resumes with a Range request when the
    connection breaks. Only bytes already handed to the caller count as read."""

    def __init__(
        self, fetcher: HttpRangeFetcher, url: str, response: Any, *, max_reopens: int = 50
    ) -> None:
        self._fetcher = fetcher
        self._url = url
        self._response = response
        self._raw = self._prepare(response)
        self.pos = 0
        self.reopens = 0
        self.max_reopens = max_reopens

    @staticmethod
    def _prepare(response: Any) -> Any:
        raw = response.raw
        raw.decode_content = True
        return raw

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        while True:
            try:
                data = self._raw.read(len(view))
            except Exception as error:  # IncompleteRead / ProtocolError / reset / timeout
                if self.reopens >= self.max_reopens:
                    raise SourceError(
                        f"stream {self._url} broke {self.reopens + 1} times at byte {self.pos}"
                    ) from error
                self.reopens += 1
                logger.warning(
                    f"stream {self._url} broke at byte {self.pos} "
                    f"({type(error).__name__}); resuming ({self.reopens}/{self.max_reopens})"
                )
                with _suppress():
                    self._response.close()
                self._fetcher._sleep(min(30.0, self._fetcher.backoff * self.reopens))
                self._response = self._fetcher._reopen_at(self._url, self.pos)
                self._fetcher.stats.add(0)
                self._raw = self._prepare(self._response)
                continue
            n = len(data)
            view[:n] = data
            self.pos += n
            self._fetcher.stats.add(n, requests=0)
            return n

    def close(self) -> None:
        if not self.closed:
            with _suppress():
                self._response.close()
        super().close()


class _suppress:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> bool:
        return True


class BytesFetcher:
    """In-memory fetcher (tests) - same interface as :class:`HttpRangeFetcher`."""

    def __init__(self, blobs: Mapping[str, bytes]) -> None:
        self.blobs = dict(blobs)
        self.stats = FetchStats()

    def size(self, url: str) -> int:
        return len(self._blob(url))

    def _blob(self, url: str) -> bytes:
        if url not in self.blobs:
            raise SourceError(f"not found: {url}")
        return self.blobs[url]

    def fetch(self, url: str, start: int, end: int) -> bytes:
        body = self._blob(url)[start:end]
        self.stats.add(len(body))
        return body

    def open_stream(self, url: str) -> IO[bytes]:
        self.stats.add(0)
        return io.BytesIO(self._blob(url))


class LocalFetcher:
    """Local files (``url`` is a path) - for already downloaded archives."""

    def __init__(self) -> None:
        self.stats = FetchStats()

    def size(self, url: str) -> int:
        return Path(url).stat().st_size

    def fetch(self, url: str, start: int, end: int) -> bytes:
        with open(url, "rb") as handle:
            handle.seek(start)
            body = handle.read(max(0, end - start))
        self.stats.add(len(body))
        return body

    def open_stream(self, url: str) -> IO[bytes]:
        self.stats.add(0)
        return open(url, "rb")


class RangeFile(io.RawIOBase):
    """Seekable read-only file over a :class:`RangeFetcher` with an LRU block cache."""

    def __init__(
        self,
        fetcher: RangeFetcher,
        url: str,
        *,
        size: int | None = None,
        block_size: int = 1 << 20,
        max_blocks: int = 64,
    ) -> None:
        super().__init__()
        self.fetcher = fetcher
        self.url = url
        self.length = fetcher.size(url) if size is None else size
        self.block_size = block_size
        self.max_blocks = max_blocks
        self._pos = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        # read_range() may be called from several threads (prefetching zip members);
        # the lock guards the LRU cache only, fetches run concurrently.
        self._lock = threading.Lock()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = self.length + offset
        else:
            raise ValueError(f"bad whence {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = pos
        return pos

    def _block(self, index: int) -> bytes:
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return cached
        start = index * self.block_size
        data = self.fetcher.fetch(self.url, start, min(self.length, start + self.block_size))
        with self._lock:
            self._cache[index] = data
            self._cache.move_to_end(index)
            while len(self._cache) > self.max_blocks:
                self._cache.popitem(last=False)
        return data

    def read_range(self, start: int, end: int) -> bytes:
        """Read ``[start, end)``. Large reads bypass the cache in one request."""
        end = min(end, self.length)
        if end <= start:
            return b""
        if end - start >= 2 * self.block_size:
            return self.fetcher.fetch(self.url, start, end)
        out = bytearray()
        pos = start
        while pos < end:
            index = pos // self.block_size
            block = self._block(index)
            offset = pos - index * self.block_size
            take = block[offset : offset + (end - pos)]
            if not take:
                break
            out += take
            pos += len(take)
        return bytes(out)

    def read(self, size: int | None = -1) -> bytes:
        end = self.length if size is None or size < 0 else self._pos + size
        data = self.read_range(self._pos, end)
        self._pos += len(data)
        return data

    def readall(self) -> bytes:
        return self.read(-1)

    def readinto(self, buffer: Any) -> int:
        view = memoryview(buffer).cast("B")
        data = self.read(len(view))
        view[: len(data)] = data
        return len(data)
