"""Deterministic selection, strict decoding, deduplication and manifests.

Precedence (brief §3): official validation first, independent test next, train last.
A candidate is skipped (and logged in ``manifests/exclusions.csv``) if it fails strict
decoding, or if its raw bytes or decoded RGB pixels already occur in any retained
image. A pixel/byte collision between different labels is a label conflict and both
images are quarantined. Backfill only comes from the next-ranked candidates of the
same source, split and stratum.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .acquire import (extract_zip_members, fetch_ditfake_files, fetch_train_members, rank_key,
                      read_train_members, sha256_bytes)
from .dataset import MANIFEST_FIELDS
from .paths import (DITFAKE_GENERATORS, IMAGES, MANIFESTS, META, RAW, SEED, TRAIN_CLASSES)
from .transforms import load_rgb_strict, rgb_digest

EXTRA_FIELDS = ["archive", "member_path", "rank", "rank_key", "pil_mode", "needs_padding", "prompt_index"]
ALL_FIELDS = MANIFEST_FIELDS + EXTRA_FIELDS

TRAIN_QUOTA = 2500           # per label per class
TEST_PROGAN_MAX = 100        # per label per class
DITFAKE_QUOTA = 500          # per label per generator
SOURCES = {0: "lsun", 1: "progan"}


def make_image_id(split: str, archive: str, member: str) -> str:
    return f"{split}_{hashlib.sha256(f'{archive}|{member}'.encode()).hexdigest()[:16]}"


class Registry:
    """Hashes of everything retained so far, across splits."""

    def __init__(self):
        self.by_file: dict[str, dict] = {}
        self.by_rgb: dict[str, dict] = {}
        self.quarantined: set[str] = set()
        self.exclusions: list[dict] = []

    def exclude(self, cand: dict, reason: str, other: str = ""):
        self.exclusions.append(dict(split=cand["split"], source=cand["source"], stratum=cand["stratum"],
                                    archive=cand["archive"], member_path=cand["member_path"],
                                    rank=cand.get("rank", ""), reason=reason, other_image_id=other))

    def check(self, rec: dict) -> tuple[bool, str, str]:
        for table, key in ((self.by_file, "file_sha256"), (self.by_rgb, "rgb_sha256")):
            hit = table.get(rec[key])
            if hit is not None:
                if hit["label"] != rec["label"]:
                    self.quarantined.add(hit["image_id"])
                    return False, f"label_conflict_{key}", hit["image_id"]
                kind = "within_split" if hit["split"] == rec["split"] else "cross_split"
                return False, f"duplicate_{key}_{kind}", hit["image_id"]
        return True, "", ""

    def add(self, rec: dict):
        self.by_file[rec["file_sha256"]] = rec
        self.by_rgb[rec["rgb_sha256"]] = rec


def describe(data: bytes) -> tuple[dict, Image.Image]:
    """Strict decode; returns basic properties and the RGB image."""
    with Image.open(io.BytesIO(data)) as im:
        fmt, mode, (w, h) = im.format, im.mode, im.size
    rgb = load_rgb_strict(data)
    return dict(format=fmt, pil_mode=mode, width=w, height=h,
                needs_padding=int(w < 256 or h < 256)), rgb


def select_stratum(cands: list[dict], quota: int | None, read_bytes, reg: Registry, extra_skip=None):
    """Walk candidates in rank order, keep the first ``quota`` valid unique ones."""
    kept = []
    for c in cands:
        if quota is not None and len(kept) >= quota:
            break
        if extra_skip is not None:
            why = extra_skip(c)
            if why:
                reg.exclude(c, why); continue
        try:
            data = read_bytes(c)
            props, rgb = describe(data)
        except Exception as e:  # corrupt / truncated / unreadable
            reg.exclude(c, f"decode_error:{type(e).__name__}"); continue
        rec = {**c, **props, "file_sha256": sha256_bytes(data), "rgb_sha256": rgb_digest(rgb)}
        ok, why, other = reg.check(rec)
        if not ok:
            reg.exclude(c, why, other); continue
        reg.add(rec)
        kept.append(rec)
    return kept


def _cand(split, source, group, cls, label, archive, member, relpath, source_id, prompt_index=""):
    return dict(split=split, source=source, generator_group=group, **{"class": cls}, label=label,
                archive=archive, member_path=member, relative_path=relpath, source_id=source_id,
                prompt_index=prompt_index, stratum=f"{group}/{cls}/{label}",
                rank_key=rank_key(source, split, member),
                image_id=make_image_id(split, archive, member))


def _ranked(cands):
    cands = sorted(cands, key=lambda c: c["rank_key"])
    for i, c in enumerate(cands):
        c["rank"] = i
    return cands


# ------------------------------------------------------------------ validation
def val_candidates():
    arc = "progan_val.zip"
    with zipfile.ZipFile(RAW / arc) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
    strata = defaultdict(list)
    for n in names:
        cls, lab, fn = n.split("/")
        if cls not in TRAIN_CLASSES:
            continue
        label = {"0_real": 0, "1_fake": 1}[lab]
        strata[(cls, label)].append(_cand("val", SOURCES[label], "progan", cls, label, arc, n,
                                          f"val/progan_val/{n}", f"cnndet_val:{cls}/{lab}/{Path(fn).stem}"))
    return {k: _ranked(v) for k, v in strata.items()}


# ------------------------------------------------------------------ ProGAN test
def test_progan_candidates():
    arc = "progan_testset.zip"
    with zipfile.ZipFile(RAW / arc) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
    strata = defaultdict(list)
    for n in names:
        parts = n.split("/")
        # expected layout discovered at audit time: [<prefix>/]progan/<class>/<0_real|1_fake>/<file>
        if len(parts) < 4 or parts[-2] not in ("0_real", "1_fake"):
            continue
        cls, lab, fn = parts[-3], parts[-2], parts[-1]
        if "progan" not in [p.lower() for p in parts[:-3]] or cls not in TRAIN_CLASSES:
            continue
        label = {"0_real": 0, "1_fake": 1}[lab]
        strata[(cls, label)].append(_cand("test", SOURCES[label], "progan", cls, label, arc, n,
                                          f"test/progan_testset/{n}", f"cnndet_test:{cls}/{lab}/{Path(fn).stem}"))
    return {k: _ranked(v) for k, v in strata.items()}


# ------------------------------------------------------------------ DiTFake
def ditfake_candidates(listing):
    strata = defaultdict(list)
    for p in listing:
        parts = p.split("/")
        if len(parts) != 5:
            continue
        _, _, gen, lab, fn = parts
        if gen not in DITFAKE_GENERATORS:
            continue
        label = {"0_real": 0, "1_fake": 1}[lab]
        if label == 0:
            source, sid, pi = "coco", f"coco_val2014:{Path(fn).stem.split('_')[-1]}", ""
        else:
            idx = int(Path(fn).stem.split("_")[-1])
            source, sid, pi = gen, f"{gen}:fake_{idx:04d}", str(idx)
        strata[(gen, label)].append(_cand("test", source, gen, "coco" if label == 0 else "generated",
                                          label, "DiTFake", p, f"test/ditfake/{p}", sid, pi))
    return {k: _ranked(v) for k, v in strata.items()}


# ------------------------------------------------------------------ train
def train_candidates():
    rows = read_train_members()
    strata = defaultdict(list)
    meta = {}
    for r in rows:
        n = r["name"]
        if n.endswith("/"):
            continue
        cls, lab, fn = n.split("/")
        if cls not in TRAIN_CLASSES:
            continue
        label = {"0_real": 0, "1_fake": 1}[lab]
        c = _cand("train", SOURCES[label], "progan", cls, label, "progan_train.zip", n,
                  f"train/progan_train/{n}", f"cnndet_train:{cls}/{lab}/{Path(fn).stem}")
        strata[(cls, label)].append(c)
        meta[n] = r
    return {k: _ranked(v) for k, v in strata.items()}, meta


# ------------------------------------------------------------------ orchestration
def write_csv(path: Path, rows: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def build_all(log=print, train_alternates: int = 120, ditfake_alternates: int = 40):
    reg = Registry()
    out: dict[str, list[dict]] = {"val": [], "test": [], "train": []}
    summary: dict = {"design": dict(seed=SEED, train_quota_per_stratum=TRAIN_QUOTA,
                                    test_progan_max_per_stratum=TEST_PROGAN_MAX,
                                    ditfake_quota_per_stratum=DITFAKE_QUOTA)}

    # 1. official validation: all eligible images of the four classes
    vz = zipfile.ZipFile(RAW / "progan_val.zip")
    for key, cands in sorted(val_candidates().items()):
        extract_zip_members(RAW / "progan_val.zip", [c["member_path"] for c in cands], IMAGES / "val" / "progan_val")
        kept = select_stratum(cands, None, lambda c: (IMAGES / c["relative_path"]).read_bytes(), reg)
        out["val"] += kept
        log(f"val {key}: {len(kept)}/{len(cands)}")

    # 2a. independent ProGAN test: common quota across the 8 strata
    tc = test_progan_candidates()
    if sorted(tc) != sorted((c, l) for c in TRAIN_CLASSES for l in (0, 1)):
        raise SystemExit(f"ProGAN test archive lacks strata: {sorted(tc)}. Diagnose before changing design.")
    picked = {}
    for key, cands in sorted(tc.items()):
        need = cands[: TEST_PROGAN_MAX + 20]
        extract_zip_members(RAW / "progan_testset.zip", [c["member_path"] for c in need], IMAGES / "test" / "progan_testset")
        picked[key] = select_stratum(need, TEST_PROGAN_MAX, lambda c: (IMAGES / c["relative_path"]).read_bytes(), reg)
    common = min(len(v) for v in picked.values())
    for key, kept in sorted(picked.items()):
        out["test"] += kept[:common]
        for extra in kept[common:]:  # trimmed to the common quota: release their hashes
            reg.exclude(extra, "above_common_quota")
            reg.by_file.pop(extra["file_sha256"], None); reg.by_rgb.pop(extra["rgb_sha256"], None)
        log(f"test progan {key}: {min(len(kept), common)} (common quota {common})")
    summary["progan_test_common_quota"] = common

    # 2b. DiTFake: 500 real COCO + 500 generated per generator, distinct prompt indices
    from .acquire import ditfake_listing
    dc = ditfake_candidates(ditfake_listing())
    used_prompts: dict[str, str] = {}
    shortfalls = {}
    for gen in DITFAKE_GENERATORS:
        kept_g = {}
        for label in (0, 1):
            cands = dc[(gen, label)]
            n_try = DITFAKE_QUOTA + ditfake_alternates
            while True:
                fetch_ditfake_files([c["member_path"] for c in cands[:n_try]], IMAGES / "test" / "ditfake", log=log)
                skip = (lambda c: (f"prompt_index_used_by:{used_prompts[c['prompt_index']]}"
                                   if c["prompt_index"] in used_prompts else "")) if label == 1 else None
                snapshot = (dict(reg.by_file), dict(reg.by_rgb), len(reg.exclusions))
                kept = select_stratum(cands[:n_try], DITFAKE_QUOTA,
                                      lambda c: (IMAGES / c["relative_path"]).read_bytes(), reg, skip)
                if len(kept) >= DITFAKE_QUOTA or n_try >= len(cands):
                    break
                reg.by_file, reg.by_rgb = snapshot[0], snapshot[1]
                del reg.exclusions[snapshot[2]:]
                n_try = min(len(cands), n_try + 200)
            kept_g[label] = kept
        n = min(len(kept_g[0]), len(kept_g[1]))
        if n < DITFAKE_QUOTA:
            shortfalls[gen] = n
        for label in (0, 1):
            out["test"] += kept_g[label][:n]
            if label == 1:
                for r in kept_g[label][:n]:
                    used_prompts[r["prompt_index"]] = gen
        log(f"test {gen}: {n} per label")
    summary["ditfake_shortfalls"] = shortfalls

    # 3. train: exactly 2,500 per label per class
    tcands, meta = train_candidates()
    manual = {}
    mpath = MANIFESTS / "manual_exclusions.csv"
    if mpath.exists():  # decisions made after visual inspection of perceptual-hash near-duplicates
        with open(mpath, newline="") as fh:
            for r in csv.DictReader(fh):
                manual[(r["split"], r["archive"], r["member_path"])] = r["reason"]
    skip_manual = lambda c: (f"manual:{manual[(c['split'], c['archive'], c['member_path'])]}"
                             if (c["split"], c["archive"], c["member_path"]) in manual else "")
    for key, cands in sorted(tcands.items()):
        n_try = TRAIN_QUOTA + train_alternates
        while True:
            fetch_train_members([meta[c["member_path"]] for c in cands[:n_try]], IMAGES / "train" / "progan_train", log=log)
            snapshot = (dict(reg.by_file), dict(reg.by_rgb), len(reg.exclusions))
            kept = select_stratum(cands[:n_try], TRAIN_QUOTA, lambda c: (IMAGES / c["relative_path"]).read_bytes(), reg,
                                  skip_manual)
            if len(kept) >= TRAIN_QUOTA:
                break
            reg.by_file, reg.by_rgb = snapshot[0], snapshot[1]
            del reg.exclusions[snapshot[2]:]
            n_try += 500
        out["train"] += kept
        log(f"train {key}: {len(kept)} (ranks used up to {kept[-1]['rank']})")

    # quarantine label conflicts
    if reg.quarantined:
        for s in out:
            out[s] = [r for r in out[s] if r["image_id"] not in reg.quarantined]
    summary["quarantined"] = sorted(reg.quarantined)

    MANIFESTS.mkdir(exist_ok=True)
    for s, rows in out.items():
        write_csv(MANIFESTS / f"{s}.csv", rows, ALL_FIELDS)
    write_csv(MANIFESTS / "exclusions.csv", reg.exclusions,
              ["split", "source", "stratum", "archive", "member_path", "rank", "reason", "other_image_id"])
    summary["counts"] = {s: dict(Counter(f"{r['generator_group']}/{r['class']}/{r['label']}" for r in rows))
                         for s, rows in out.items()}
    summary["exclusion_reasons"] = dict(Counter(e["reason"].split(":")[0] for e in reg.exclusions))
    (MANIFESTS / "build_summary.json").write_text(json.dumps(summary, indent=2))
    return out, summary
