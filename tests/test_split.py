import copy

import pytest

from safe_oel.audit import AuditError, assert_manifests
from safe_oel.data_pipeline import Registry, select_stratum, _ranked
from safe_oel.acquire import rank_key


def _small(fixture_set):
    root, rows = fixture_set
    return root, copy.deepcopy(rows)


def _assert(root, rows):
    return assert_manifests(rows["train"], rows["val"], rows["test"], image_root=root / "images",
                            train_quota=4, classes=("car", "cat"), generators=("genA", "genB"), ditfake_target=3)


def test_fixture_manifests_pass(fixture_set):
    root, rows = _small(fixture_set)
    rep = _assert(root, rows)
    assert rep["zero_overlap"] and rep["files_verified"] > 0


def test_deliberate_cross_split_duplicate_fails(fixture_set):
    root, rows = _small(fixture_set)
    dup = dict(rows["val"][0]); dup["split"] = "train"; dup["image_id"] = "train_dup"; dup["source_id"] = "dup"
    rows["train"][0] = {**rows["train"][0], "file_sha256": dup["file_sha256"], "rgb_sha256": dup["rgb_sha256"]}
    with pytest.raises(AuditError, match="collision|duplicate"):
        _assert(root, rows)


def test_count_mismatch_fails(fixture_set):
    root, rows = _small(fixture_set)
    rows["train"] = rows["train"][:-1]
    with pytest.raises(AuditError):
        _assert(root, rows)


def test_label_mapping_mismatch_fails(fixture_set):
    root, rows = _small(fixture_set)
    rows["train"][0]["label"] = 1 - rows["train"][0]["label"]
    with pytest.raises(AuditError):
        _assert(root, rows)


def test_test_imbalance_fails(fixture_set):
    root, rows = _small(fixture_set)
    rows["test"] = [r for r in rows["test"] if not (r["generator_group"] == "genA" and r["label"] == 1)][:] + \
                   [r for r in rows["test"] if r["generator_group"] == "genA" and r["label"] == 1][:-1]
    with pytest.raises(AuditError, match="unbalanced"):
        _assert(root, rows)


def test_registry_rejects_duplicates_and_corrupt(tmp_path):
    from PIL import Image
    import io
    buf = io.BytesIO(); Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG"); png = buf.getvalue()
    buf2 = io.BytesIO(); Image.new("RGB", (8, 8), (10, 20, 30)).save(buf2, format="BMP"); bmp = buf2.getvalue()
    data = {"a": png, "b": png, "c": bmp, "d": png[:40]}  # b: byte dup, c: pixel dup, d: truncated
    cands = []
    for k in "abcd":
        cands.append(dict(split="train", source="lsun", stratum="s", archive="x", member_path=k,
                          rank_key=rank_key("lsun", "train", k), image_id=k, label=0))
    reg = Registry()
    kept = select_stratum(cands, None, lambda c: data[c["member_path"]], reg)
    assert [k["image_id"] for k in kept] == ["a"]
    reasons = sorted(e["reason"].split(":")[0] for e in reg.exclusions)
    assert reasons == ["decode_error", "duplicate_file_sha256_within_split", "duplicate_rgb_sha256_within_split"]


def test_rank_is_deterministic_and_not_sorted_prefix():
    names = [f"car/0_real/{i:05d}.png" for i in range(100)]
    c1 = _ranked([dict(rank_key=rank_key("lsun", "train", n), n=n) for n in names])
    c2 = _ranked([dict(rank_key=rank_key("lsun", "train", n), n=n) for n in reversed(names)])
    assert [c["n"] for c in c1] == [c["n"] for c in c2]
    assert [c["n"] for c in c1][:10] != names[:10]
