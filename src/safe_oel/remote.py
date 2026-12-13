"""Verified random access to a ZIP stored (Copy method) inside a split 7z archive.

``progan_train.7z.001..007`` (74.9 GB) hold exactly one member, ``progan_train.zip``,
stored with 7z method *Copy* starting at byte 32 of the concatenated volumes (verified
with ``7z l -slt`` on sparse placeholders, see ``scripts/verify_7z_structure.py``).
The inner ZIP is therefore a contiguous byte range of the concatenation. We read its
central directory with Python ``zipfile`` and fetch only the selected members with HTTP
range requests against the pinned dataset revision. Every fetched member is decompressed
and checked against the CRC-32 and size recorded in the central directory; the retained
bytes are then SHA-256 hashed into the manifest.

This avoids storing ~75 GB of volumes plus a ~75 GB extracted ZIP on a disk with
156 GiB free, and keeps the original member bytes unchanged.
"""
from __future__ import annotations

import io
import struct
import threading
import time
import zlib
import zipfile
from dataclasses import dataclass

import requests

_session_local = threading.local()


def _session() -> requests.Session:
    s = getattr(_session_local, "s", None)
    if s is None:
        s = requests.Session()
        s.headers["User-Agent"] = "safe-oel-reproduction/1.0 (python-requests)"
        _session_local.s = s
    return s


class RangeError(RuntimeError):
    pass


_redirect_cache: dict[str, tuple[str, float]] = {}
_redirect_lock = threading.Lock()


def _resolve(url: str, force: bool = False) -> str:
    """Resolve the HF redirect once and reuse the signed CDN URL for ~20 minutes."""
    now = time.time()
    with _redirect_lock:
        hit = _redirect_cache.get(url)
        if hit and not force and now - hit[1] < 1200:
            return hit[0]
    r = _session().head(url, allow_redirects=False, timeout=60)
    loc = r.headers.get("Location") if r.status_code in (301, 302, 303, 307, 308) else None
    target = requests.compat.urljoin(url, loc) if loc else url
    with _redirect_lock:
        _redirect_cache[url] = (target, now)
    return target


def fetch_range(url: str, start: int, end_inclusive: int, retries: int = 8) -> bytes:
    """GET bytes [start, end_inclusive] with retries; verifies the returned length."""
    want = end_inclusive - start + 1
    last = None
    for attempt in range(retries):
        try:
            target = _resolve(url, force=attempt > 0)
            r = _session().get(target, headers={"Range": f"bytes={start}-{end_inclusive}"},
                               timeout=(30, 300))
            if r.status_code in (401, 403, 410):
                last = RangeError(f"HTTP {r.status_code}")
                continue
            if r.status_code != 206:
                raise RangeError(f"expected 206, got {r.status_code} for {url}")
            data = r.content
            if len(data) != want:
                raise RangeError(f"short read {len(data)} != {want}")
            return data
        except (requests.RequestException, RangeError) as e:  # pragma: no cover - network
            last = e
            time.sleep(min(60, 2 ** attempt))
    raise RangeError(f"failed range {start}-{end_inclusive} of {url}: {last}")


class ConcatRangeFile(io.RawIOBase):
    """Seekable read-only view of ``[offset, offset+length)`` of concatenated remote parts."""

    def __init__(self, parts: list[tuple[str, int]], offset: int, length: int):
        self.parts = parts
        self.starts = []
        acc = 0
        for _, size in parts:
            self.starts.append(acc)
            acc += size
        self.total = acc
        assert offset + length <= self.total
        self.offset = offset
        self.length = length
        self.pos = 0
        self.bytes_fetched = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, pos, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = pos
        elif whence == io.SEEK_CUR:
            self.pos += pos
        elif whence == io.SEEK_END:
            self.pos = self.length + pos
        if self.pos < 0:
            raise ValueError("negative seek")
        return self.pos

    def pread(self, pos: int, n: int) -> bytes:
        """Read n bytes at logical position pos (spanning volumes if needed)."""
        n = max(0, min(n, self.length - pos))
        out = []
        absolute = self.offset + pos
        remaining = n
        while remaining > 0:
            idx = max(i for i, s in enumerate(self.starts) if s <= absolute)
            url, size = self.parts[idx]
            local = absolute - self.starts[idx]
            take = min(remaining, size - local)
            out.append(fetch_range(url, local, local + take - 1))
            absolute += take
            remaining -= take
        data = b"".join(out)
        self.bytes_fetched += len(data)
        return data

    def readinto(self, b):
        data = self.pread(self.pos, len(b))
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        data = self.pread(self.pos, n)
        self.pos += len(data)
        return data


@dataclass
class Member:
    name: str
    header_offset: int
    compress_size: int
    file_size: int
    crc: int
    compress_type: int


def read_central_directory(f: ConcatRangeFile) -> list[Member]:
    zf = zipfile.ZipFile(f)  # zipfile reads the EOCD and the central directory in one read
    return [Member(i.filename, i.header_offset, i.compress_size, i.file_size, i.CRC,
                   i.compress_type) for i in zf.infolist()]


def fetch_member(f: ConcatRangeFile, m: Member, extra_guess: int = 64) -> bytes:
    """Fetch and verify one member; raises on any CRC/size/header mismatch."""
    name_len = len(m.name.encode("utf-8"))
    want = 30 + name_len + extra_guess + m.compress_size
    buf = f.pread(m.header_offset, want)
    if buf[:4] != b"PK\x03\x04":
        raise RangeError(f"bad local header signature for {m.name}")
    n, e = struct.unpack("<HH", buf[26:30])
    start = 30 + n + e
    if len(buf) < start + m.compress_size:
        buf += f.pread(m.header_offset + len(buf), start + m.compress_size - len(buf))
    raw = buf[start:start + m.compress_size]
    if m.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif m.compress_type == zipfile.ZIP_DEFLATED:
        d = zlib.decompressobj(-15)
        data = d.decompress(raw) + d.flush()
    else:
        raise RangeError(f"unsupported compression {m.compress_type} for {m.name}")
    if len(data) != m.file_size:
        raise RangeError(f"size mismatch for {m.name}: {len(data)} != {m.file_size}")
    if (zlib.crc32(data) & 0xFFFFFFFF) != m.crc:
        raise RangeError(f"CRC mismatch for {m.name}")
    return data
