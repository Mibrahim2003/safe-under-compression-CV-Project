"""End-to-end report build on FIXTURE predictions (synthetic scores, never results)."""
import json

import numpy as np
import pandas as pd

from safe_oel import report


def test_report_build_on_fixture(fixture_set, tmp_path, monkeypatch):
    root, rows = fixture_set
    test_rows = rows["test"]
    rng = np.random.default_rng(1)
    preds = []
    for r in test_rows:
        for c in report.CONDS:
            for m, t in (("full", 0.45), ("no_mask", 0.55)):
                s = float(np.clip(rng.normal(0.35 + 0.3 * r["label"], 0.2), 0, 1))
                preds.append(dict(image_id=r["image_id"], generator_group=r["generator_group"],
                                  source_id=r["source_id"], label=r["label"], condition=c, model=m,
                                  checkpoint_hash="FIXTURE", score=s, threshold=t, prediction=int(s >= t)))
    runs = tmp_path / "runs"; (runs / "eval").mkdir(parents=True)
    pd.DataFrame(preds).to_csv(runs / "eval" / "predictions.csv", index=False)
    frozen = {"models": {}}
    for m, rid in (("full", "A"), ("no_mask", "B")):
        (runs / rid).mkdir()
        hist = [dict(epoch=e, train_loss=0.7 - 0.01 * e, val_ce_loss=0.6, val_ap=0.8 + 0.01 * e) for e in range(5)]
        (runs / rid / "metrics.jsonl").write_text("".join(json.dumps(h) + "\n" for h in hist))
        frozen["models"][m] = dict(run_id=rid, epoch=4)
    (runs / "frozen.json").write_text(json.dumps(frozen))
    man = tmp_path / "manifests"; man.mkdir()
    (man / "test.csv").write_text((root / "test.csv").read_text())
    monkeypatch.setattr(report, "RUNS", runs)
    monkeypatch.setattr(report, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(report, "MANIFESTS", man)
    monkeypatch.setattr(report, "IMAGES", root / "images")
    monkeypatch.setattr(report, "DITFAKE_GENERATORS", ("genA", "genB"))
    monkeypatch.setattr(report, "GROUPS", ["progan", "genA", "genB"])
    monkeypatch.setattr(report, "SHORT", {"progan": "ProGAN", "genA": "genA", "genB": "genB"})
    res = report.build(log=lambda s: None, n_boot=50)
    out = tmp_path / "reports"
    for f in ("learning_curves", "ap_vs_jpeg", "accuracy_vs_jpeg", "confusion_original", "confusion_q50",
              "forest_ap_diff", "score_hist"):
        assert (out / "figures" / f"{f}.png").stat().st_size > 1000
    ml = pd.read_csv(out / "tables" / "metrics_long.csv")
    assert len(ml) == 2 * 3 * 4 and set(ml.condition) == set(report.CONDS)
    bs = pd.read_csv(out / "tables" / "bootstrap.csv")
    assert "unseen_mean" in set(bs.generator_group)
    assert res["n_predictions"] == len(test_rows) * 8
