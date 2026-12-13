"""Data acquisition: listings, deterministic selection and verified fetching.

Run through ``python -m safe_oel.cli data`` (``make data``). Every step is resumable:
listings are cached in ``data/meta``; retained images are written atomically into
``data/images`` and re-verified against their recorded hashes on rerun.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .paths import (CNNDET_REPO, CNNDET_REV, DITFAKE_GENERATORS, DITFAKE_REPO, DITFAKE_REV,
                    IMAGES, META, RAW, SEED, TRAIN_CLASSES, hf_url)

TRAIN_VOLUMES = [(f"progan_train.7z.{i:03d}", 10737418240 if i < 7 else 10499493436) for i in range(1, 8)]
INNER_ZIP_OFFSET = 32
INNER_ZIP_SIZE = 74924002746


def rank_key(source: str, split: str, relpath: str, seed: int = SEED) -> str:
    """Deterministic rank: SHA-256 of seed, source, split and normalized relative path."""
    norm = relpath.replace("\\", "/").lstrip("./")
    return hashlib.sha256(f"{seed}|{source}|{split}|{norm}".encode()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def atomic_write_bytes(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


# ----------------------------------------------------------------- ProGAN train listing
def train_concat():
    from .remote import ConcatRangeFile
    parts = [(hf_url(CNNDET_REPO, CNNDET_REV, n), s) for n, s in TRAIN_VOLUMES]
    return ConcatRangeFile(parts, INNER_ZIP_OFFSET, INNER_ZIP_SIZE)


def list_train_members(force: bool = False) -> Path:
    """Central directory of the inner progan_train.zip -> data/meta/progan_train_members.csv."""
    from .remote import read_central_directory
    out = META / "progan_train_members.csv"
    if out.exists() and not force:
        return out
    f = train_concat()
    members = read_central_directory(f)
    META.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "header_offset", "compress_size", "file_size", "crc", "compress_type"])
        for m in members:
            w.writerow([m.name, m.header_offset, m.compress_size, m.file_size, m.crc, m.compress_type])
    os.replace(tmp, out)
    info = dict(n_entries=len(members), bytes_fetched_for_listing=f.bytes_fetched,
                revision=CNNDET_REV, inner_zip_offset=INNER_ZIP_OFFSET, inner_zip_size=INNER_ZIP_SIZE)
    (META / "progan_train_members.json").write_text(json.dumps(info, indent=2))
    return out


def read_train_members() -> list[dict]:
    with open(META / "progan_train_members.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("header_offset", "compress_size", "file_size", "crc", "compress_type"):
            r[k] = int(r[k])
    return rows


def fetch_train_members(rows: list[dict], dest_root: Path, workers: int = 6, log=print):
    """Fetch the given central-directory rows, verify CRC/size, write original bytes."""
    from .remote import Member, fetch_member
    f = train_concat()
    todo = []
    for r in rows:
        p = dest_root / r["name"]
        if p.exists() and p.stat().st_size == r["file_size"]:
            import zlib
            if (zlib.crc32(p.read_bytes()) & 0xFFFFFFFF) == r["crc"]:
                continue
        todo.append(r)
    log(f"train fetch: {len(rows) - len(todo)} present, {len(todo)} to fetch")
    done = 0

    def one(r):
        m = Member(r["name"], r["header_offset"], r["compress_size"], r["file_size"], r["crc"], r["compress_type"])
        data = fetch_member(f, m)
        atomic_write_bytes(dest_root / r["name"], data)
        return len(data)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in todo]
        for fu in as_completed(futs):
            fu.result()
            done += 1
            if done % 500 == 0:
                log(f"  fetched {done}/{len(todo)}")
    return len(todo)


# ----------------------------------------------------------------- DiTFake
def ditfake_listing() -> list[str]:
    info = json.loads((META / "ditfake_info.json").read_text())
    assert info["sha"] == DITFAKE_REV, (info["sha"], DITFAKE_REV)
    return [s["rfilename"] for s in info["siblings"] if s["rfilename"].startswith("DiTFake/test/")]


def fetch_ditfake_files(paths: list[str], dest_root: Path, workers: int = 4, log=print):
    import time
    import requests
    todo = [p for p in paths if not (dest_root / p).exists()]
    log(f"DiTFake fetch: {len(paths) - len(todo)} present, {len(todo)} to fetch")
    sess = requests.Session()
    sess.headers["User-Agent"] = "safe-oel-reproduction/1.0 (python-requests)"

    def one(p):
        url = hf_url(DITFAKE_REPO, DITFAKE_REV, p)
        for attempt in range(10):
            try:
                r = sess.get(url, timeout=(30, 300))
                if r.status_code == 429:
                    time.sleep(int(r.headers.get("Retry-After", "30")) + 1); continue
                r.raise_for_status()
                exp = r.headers.get("Content-Length")
                if exp is not None and int(exp) != len(r.content):
                    raise IOError("length mismatch")
                atomic_write_bytes(dest_root / p, r.content)
                return len(r.content)
            except Exception as e:  # pragma: no cover - network
                last = e
                time.sleep(min(60, 2 ** attempt))
        raise IOError(f"failed {p}: {last}")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fu in as_completed([ex.submit(one, p) for p in todo]):
            fu.result(); done += 1
            if done % 250 == 0:
                log(f"  fetched {done}/{len(todo)}")


# ----------------------------------------------------------------- local zips
def extract_zip_members(zip_path: Path, names: list[str], dest_root: Path):
    """Copy chosen members' original bytes out of a local zip (CRC checked by zipfile)."""
    with zipfile.ZipFile(zip_path) as zf:
        for n in names:
            p = dest_root / n
            info = zf.getinfo(n)
            if p.exists() and p.stat().st_size == info.file_size:
                continue
            atomic_write_bytes(p, zf.read(n))
