"""Manifest audit: hard integrity assertions plus a composition/shortcut report.

``assert_manifests`` raises ``AuditError`` on any violation, so a deliberately broken
manifest makes ``make data``/``make test`` fail. Before freezing, test data is inspected
for integrity and composition only; it is never scored here.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .dataset import MANIFEST_FIELDS, file_sha256, read_manifest
from .paths import DITFAKE_GENERATORS, IMAGES, MANIFESTS, TRAIN_CLASSES


class AuditError(AssertionError):
    pass


def _req(cond, msg):
    if not cond:
        raise AuditError(msg)


def assert_manifests(train, val, test, image_root: Path = IMAGES, check_files: bool = True,
                     train_quota: int = 2500, classes=TRAIN_CLASSES, generators=DITFAKE_GENERATORS,
                     ditfake_target: int = 500) -> dict:
    report = {}
    for name, rows in (("train", train), ("val", val), ("test", test)):
        _req(all(set(MANIFEST_FIELDS) <= set(r) for r in rows), f"{name}: missing manifest fields")
        _req(all(r["split"] == name for r in rows), f"{name}: split column mismatch")
        _req(all(r["label"] in (0, 1) for r in rows), f"{name}: label outside {{0,1}}")
        ids = [r["image_id"] for r in rows]
        _req(len(ids) == len(set(ids)), f"{name}: duplicate image_id")
        keys = [(r["generator_group"], r["source_id"]) for r in rows]
        _req(len(keys) == len(set(keys)), f"{name}: duplicate comparison key (generator_group, source_id)")
        for r in rows:  # label mapping: real=0 (lsun/coco), generated=1
            if r["label"] == 0:
                _req(r["source"] in ("lsun", "coco"), f"{name}: real row with source {r['source']}")
            else:
                _req(r["source"] in ("progan",) + tuple(generators), f"{name}: generated row with source {r['source']}")
            if "0_real" in r.get("member_path", "") or "1_fake" in r.get("member_path", ""):
                _req(("1_fake" in r["member_path"]) == (r["label"] == 1), f"{name}: folder/label mismatch {r['image_id']}")

    # exact train counts
    c = Counter((r["class"], r["label"]) for r in train)
    for cls in classes:
        for lab in (0, 1):
            _req(c.get((cls, lab), 0) == train_quota, f"train: {cls}/{lab} has {c.get((cls, lab), 0)} != {train_quota}")
    _req(len(train) == train_quota * 2 * len(classes), "train: total count wrong")
    report["train_counts"] = {f"{k[0]}/{k[1]}": v for k, v in sorted(c.items())}

    # validation: only the four classes, both labels present
    cv = Counter((r["class"], r["label"]) for r in val)
    _req(set(k[0] for k in cv) == set(classes), "val: class coverage differs from train classes")
    report["val_counts"] = {f"{k[0]}/{k[1]}": v for k, v in sorted(cv.items())}

    # test balance per generator group, ProGAN per class
    ct = Counter((r["generator_group"], r["label"]) for r in test)
    groups = sorted(set(r["generator_group"] for r in test))
    _req(set(groups) == {"progan", *generators}, f"test: generator groups {groups}")
    for g in groups:
        _req(ct[(g, 0)] == ct[(g, 1)] and ct[(g, 0)] > 0, f"test: {g} unbalanced {ct[(g, 0)]} vs {ct[(g, 1)]}")
    cp = Counter((r["class"], r["label"]) for r in test if r["generator_group"] == "progan")
    _req(len(set(cp.values())) == 1 and set(k[0] for k in cp) == set(classes), f"test: ProGAN strata uneven {cp}")
    for g in generators:
        if ct[(g, 0)] != ditfake_target:
            report.setdefault("ditfake_shortfall", {})[g] = ct[(g, 0)]
    report["test_counts"] = {f"{k[0]}/{k[1]}": v for k, v in sorted(ct.items())}

    # zero overlap across splits by raw bytes and decoded pixels
    for key in ("file_sha256", "rgb_sha256"):
        owner = {}
        for name, rows in (("val", val), ("test", test), ("train", train)):
            seen = set()
            for r in rows:
                h = r[key]
                _req(h not in seen, f"{name}: within-split duplicate {key} {r['image_id']}")
                seen.add(h)
                _req(h not in owner, f"cross-split collision {key}: {r['image_id']} ({name}) vs {owner.get(h)}")
            for r in rows:
                owner[r[key]] = (name, r["image_id"])
    report["zero_overlap"] = True

    if check_files:
        bad = [r["image_id"] for rows in (train, val, test) for r in rows
               if file_sha256(Path(image_root) / r["relative_path"]) != r["file_sha256"]]
        _req(not bad, f"{len(bad)} retained files fail their recorded SHA-256, e.g. {bad[:3]}")
        report["files_verified"] = len(train) + len(val) + len(test)
    return report


# ------------------------------------------------------------------ composition / shortcuts
def blockiness(img) -> float:
    """Ratio of luminance gradient energy on 8-px grid lines to elsewhere (JPEG-history hint)."""
    a = np.asarray(img.convert("L"), dtype=np.float32)
    if a.shape[0] < 32 or a.shape[1] < 32:
        return float("nan")
    dx = np.abs(np.diff(a, axis=1))
    cols = np.arange(dx.shape[1])
    on = dx[:, (cols % 8) == 7].mean()
    off = dx[:, (cols % 8) != 7].mean()
    return float(on / max(off, 1e-6))


def composition(rows_by_split: dict, image_root: Path = IMAGES, blockiness_sample: int = 200) -> dict:
    from PIL import Image
    out = {}
    for split, rows in rows_by_split.items():
        groups = defaultdict(list)
        for r in rows:
            groups[(r["generator_group"], r["source"], r["label"])].append(r)
        for (g, src, lab), rs in sorted(groups.items()):
            fmt = Counter(r["format"] for r in rs)
            dims = Counter(f"{r['width']}x{r['height']}" for r in rs)
            pad = sum(int(r["width"] < 256 or r["height"] < 256) for r in rs)
            rng = np.random.default_rng(0)
            pick = rng.choice(len(rs), size=min(blockiness_sample, len(rs)), replace=False)
            bl = [blockiness(Image.open(Path(image_root) / rs[i]["relative_path"])) for i in pick]
            out[f"{split}|{g}|{src}|label{lab}"] = dict(
                n=len(rs), formats=dict(fmt), top_dims=dict(dims.most_common(5)), n_distinct_dims=len(dims),
                padding_needed=pad, padding_fraction=pad / len(rs),
                median_blockiness_8x8=float(np.nanmedian(bl)), blockiness_sample=len(bl),
                min_side_median=float(np.median([min(r["width"], r["height"]) for r in rs])))
    flags = []
    for split in rows_by_split:
        keys = [k for k in out if k.startswith(split + "|")]
        by_group = defaultdict(dict)
        for k in keys:
            _, g, _, lab = k.split("|")
            by_group[g][lab] = out[k]
        for g, d in by_group.items():
            if "label0" in d and "label1" in d:
                f0, f1 = set(d["label0"]["formats"]), set(d["label1"]["formats"])
                if f0 != f1:
                    flags.append(f"{split}/{g}: file format differs by label (real {sorted(f0)} vs generated {sorted(f1)})")
                b0, b1 = d["label0"]["median_blockiness_8x8"], d["label1"]["median_blockiness_8x8"]
                if abs(b0 - b1) > 0.15:
                    flags.append(f"{split}/{g}: 8x8 blockiness differs by label (real {b0:.2f} vs generated {b1:.2f}) -> different JPEG histories")
                s0, s1 = d["label0"]["min_side_median"], d["label1"]["min_side_median"]
                if s0 != s1:
                    flags.append(f"{split}/{g}: median short side differs by label (real {s0:.0f} vs generated {s1:.0f})")
                p0, p1 = d["label0"]["padding_fraction"], d["label1"]["padding_fraction"]
                if abs(p0 - p1) > 0.01:
                    flags.append(f"{split}/{g}: crop padding frequency differs by label ({p0:.3f} vs {p1:.3f})")
    return dict(groups=out, shortcut_flags=flags)


def phash_near_duplicates(rows_by_split: dict, image_root: Path = IMAGES, max_dist: int = 4):
    """Cross-split perceptual-hash pairs within ``max_dist`` bits. Reported, never auto-deleted."""
    import imagehash
    from PIL import Image
    hashes, meta = [], []
    for split, rows in rows_by_split.items():
        for r in rows:
            with Image.open(Path(image_root) / r["relative_path"]) as im:
                h = imagehash.phash(im.convert("RGB"))
            hashes.append(int(str(h), 16)); meta.append((split, r["image_id"], r["label"], r["generator_group"]))
    H = np.array(hashes, dtype=np.uint64)
    splits = np.array([m[0] for m in meta])
    pairs = []
    for i in range(len(H)):
        later = np.arange(i + 1, len(H))
        later = later[splits[later] != splits[i]]
        if not len(later):
            continue
        x = np.bitwise_xor(H[later], H[i])
        d = _popcount(x)
        for j in later[d <= max_dist]:
            pairs.append(dict(a=meta[i][1], a_split=meta[i][0], b=meta[j][1], b_split=meta[j][0],
                              distance=int(bin(int(H[i] ^ H[j])).count("1")), same_label=meta[i][2] == meta[j][2]))
    return pairs, dict(zip([m[1] for m in meta], [f"{h:016x}" for h in hashes]))


def _popcount(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.uint64)
    b = x.view(np.uint8).reshape(-1, 8)
    return np.unpackbits(b, axis=1).sum(axis=1)


def run_audit(log=print) -> dict:
    tr, va, te = (read_manifest(MANIFESTS / f"{s}.csv") for s in ("train", "val", "test"))
    rep = dict(assertions=assert_manifests(tr, va, te))
    log("hard assertions passed")
    rep["composition"] = composition({"train": tr, "val": va, "test": te})
    pairs, ph = phash_near_duplicates({"train": tr, "val": va, "test": te})
    rep["phash_cross_split_pairs_le4"] = len(pairs)
    import csv
    with open(MANIFESTS / "near_duplicates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["a", "a_split", "b", "b_split", "distance", "same_label"])
        w.writeheader(); w.writerows(pairs)
    with open(MANIFESTS / "phash.csv", "w") as f:
        f.write("image_id,phash\n" + "".join(f"{k},{v}\n" for k, v in ph.items()))
    hashes = {}
    for s in ("train", "val", "test"):
        hashes[s] = file_sha256(MANIFESTS / f"{s}.csv")
    rep["manifest_sha256"] = hashes
    (MANIFESTS / "audit.json").write_text(json.dumps(rep, indent=2))
    (MANIFESTS / "hashes.sha256").write_text("".join(f"{v}  manifests/{k}.csv\n" for k, v in hashes.items()))
    return rep


def write_markdown(out=None) -> str:
    """reports/data_audit.md from manifests/audit.json, build_summary.json and exclusions."""
    import csv as _csv
    from .paths import REPORTS
    a = json.loads((MANIFESTS / "audit.json").read_text())
    b = json.loads((MANIFESTS / "build_summary.json").read_text())
    ex = list(_csv.DictReader(open(MANIFESTS / "exclusions.csv")))
    L = ["# Data audit", "", "_Generated from manifests/audit.json, build_summary.json and exclusions.csv._", "",
         "## Audited counts", "", "| split | stratum | n |", "|---|---|---|"]
    for split, d in b["counts"].items():
        for k, v in sorted(d.items()):
            L.append(f"| {split} | {k} | {v} |")
    L += ["", "## Integrity", "",
          f"- Hard assertions passed: exact train counts, test balance per generator, unique image IDs and comparison keys, "
          f"label mapping (real = 0 for LSUN/COCO, generated = 1), **zero cross-split overlap** by raw bytes and decoded RGB "
          f"pixels, {a['assertions'].get('files_verified')} retained files re-hashed.",
          f"- Exclusions ({len(ex)}): " + ", ".join(f"{k}: {v}" for k, v in b["exclusion_reasons"].items()) + ".",
          "  No file failed strict decoding; no byte- or pixel-identical duplicates were found.",
          "- `prompt_index_used_by`: a generated DiTFake candidate whose prompt index (`fake_NNNN`) had already been "
          "retained for an earlier generator was skipped and backfilled, so no prompt is shared across generator groups.",
          "- `manual`: two train LSUN images removed after inspecting perceptual-hash near-duplicates "
          "(manifests/manual_exclusions.csv): one is the same photograph as a ProGAN-test real image (pHash distance 0), the "
          "other the same underlying photograph as a validation image with different caption overlays (distance 8). "
          "Both were backfilled from the next-ranked train candidates of the same stratum before any training.",
          f"- Cross-split pHash pairs within 4 bits after the rebuild: {a['phash_cross_split_pairs_le4']}. Pairs at 6–8 bits "
          "were inspected visually (17 remaining) and are different pictures with similar composition (e.g. product shots "
          "of chairs on white backgrounds); they are kept and listed here as unresolved similarities.",
          f"- Manifest SHA-256: " + ", ".join(f"{k} `{v}`" for k, v in a["manifest_sha256"].items()), "",
          "## Composition and shortcut audit", "",
          "| split · group · source · label | n | formats | top dims | distinct dims | crop padding | median 8×8 blockiness |",
          "|---|---|---|---|---|---|---|"]
    for k, v in a["composition"]["groups"].items():
        dims = ", ".join(f"{d} ({n})" for d, n in list(v["top_dims"].items())[:2])
        L.append(f"| {k.replace('|', ' · ')} | {v['n']} | {v['formats']} | {dims} | {v['n_distinct_dims']} | "
                 f"{v['padding_needed']} ({v['padding_fraction']:.1%}) | {v['median_blockiness_8x8']:.3f} |")
    L += ["", "### Flags", ""] + [f"- {f}" for f in a["composition"]["shortcut_flags"]]
    L += ["", "**Interpretation.** In all three unseen benchmarks the real class is COCO JPEG at roughly 640×427, and the "
          "generated class is lossless 1024×1024 PNG. So file format, prior JPEG history and native resolution (hence the "
          "scale of content in the 256×256 centre crop) all differ by label. A detector can separate these classes using "
          "cues unrelated to generator architecture. Re-compressing both classes to the same JPEG quality removes the "
          "*format* difference but not the earlier compression of the real images. Train/val/ProGAN-test images are all "
          "256×256 PNG for both labels. The blockiness statistic (gradient energy on 8-px boundaries ÷ elsewhere, 200 "
          "images per group) is a weak indicator and is reported for completeness only.",
          "", "Test data were inspected only for integrity and composition before freezing; no test image was scored."]
    text = "\n".join(L) + "\n"
    (REPORTS / "data_audit.md").write_text(text)
    return text
