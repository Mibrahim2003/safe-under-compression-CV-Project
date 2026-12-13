import numpy as np
import pandas as pd
import pytest

from safe_oel.metrics import binary_metrics, select_threshold, stratified_bootstrap_indices
from safe_oel.report import paired_bootstrap, join_predictions


def test_metric_reference_case():
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9], 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["real_fpr"] == 0.5 and m["generated_fnr"] == 0.5
    assert m["ap"] == pytest.approx(5 / 6)


def test_threshold_rule_and_ties():
    # perfectly separable: many cutoffs reach bacc 1; tie-break to closest to 0.5
    t = select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert t["balanced_accuracy"] == 1.0
    assert t["threshold"] == 0.5
    # all-negative endpoint is a candidate
    t2 = select_threshold([0, 1], [0.9, 0.1])
    assert t2["all_negative_endpoint"] > 0.9
    assert t2["balanced_accuracy"] == 0.5
    # score >= threshold means generated
    t3 = select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4])
    m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4], t3["threshold"])
    assert m["balanced_accuracy"] == 1.0 and t3["threshold"] == 0.3


def _fake_preds(seed=0, n=40):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        lab = i % 2
        for c in ("original", "q95", "q75", "q50"):
            s = float(np.clip(rng.normal(0.3 + 0.4 * lab, 0.2), 0, 1))
            for m in ("full", "no_mask"):
                rows.append(dict(image_id=f"x{i}", generator_group="g", source_id=f"s{i}", label=lab,
                                 condition=c, model=m, checkpoint_hash="h", score=s, threshold=0.5,
                                 prediction=int(s >= 0.5)))
    return pd.DataFrame(rows)


def test_identical_models_give_zero_differences():
    df = _fake_preds()
    res = paired_bootstrap(df, n_boot=200, seed=2025)
    sub = res[res.comparison == "full_minus_no_mask"]
    assert np.allclose(sub[["observed", "lo", "hi"]].to_numpy(dtype=float), 0.0)


def test_shuffle_does_not_change_join():
    df = _fake_preds()
    a = join_predictions(df)
    b = join_predictions(df.sample(frac=1.0, random_state=3))
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_bootstrap_is_stratified():
    labels = np.array([0] * 7 + [1] * 3)
    d = stratified_bootstrap_indices(labels, 50, np.random.default_rng(0))
    assert d.shape == (50, 10)
    assert (labels[d].sum(axis=1) == 3).all()
