"""Tables, paired bootstrap intervals and figures, computed only from saved artifacts.

Inputs: runs/eval/predictions.csv, runs/frozen.json, runs/*/metrics.jsonl, manifests.
Outputs: reports/tables/*.csv|md, reports/figures/*.png, reports/results.json.
Nothing here trains, scores or changes a model.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .metrics import binary_metrics, percentile_interval, stratified_bootstrap_indices
from .paths import DITFAKE_GENERATORS, IMAGES, MANIFESTS, REPORTS, RUNS

CONDS = ["original", "q95", "q75", "q50"]
MODELS = ["full", "no_mask"]
GROUPS = ["progan", *DITFAKE_GENERATORS]
SHORT = {"progan": "ProGAN", "FLUX.1-schnell": "FLUX.1-schnell", "PixArt-Sigma-XL-2-1024-MS": "PixArt-Σ",
         "stable-diffusion-3-medium-diffusers": "SD3-medium"}
LABEL = {"full": "A · full (mask)", "no_mask": "B · no_mask"}
STYLE = {"full": dict(color="#257de0", marker="o", linestyle="-"),
         "no_mask": dict(color="#f47230", marker="s", linestyle="--")}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


# ------------------------------------------------------------------ data
def load_predictions(path: Path | None = None) -> pd.DataFrame:
    path = path or (RUNS / "eval" / "predictions.csv")
    df = pd.read_csv(path, dtype={"image_id": str, "source_id": str}, float_precision="round_trip")
    df["score"] = df["score"].astype(float)
    df["threshold"] = df["threshold"].astype(float)
    return df


def join_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Wide keyed table: one row per image, columns score/pred per (model, condition)."""
    w = df.pivot_table(index=["image_id", "generator_group", "label"], columns=["model", "condition"],
                       values=["score", "prediction"], aggfunc="first")
    w.columns = [f"{v}|{m}|{c}" for v, m, c in w.columns]
    w = w.reset_index().sort_values("image_id", kind="mergesort").reset_index(drop=True)
    return w[sorted(w.columns)]


def thresholds(df):
    t = df.groupby("model")["threshold"].unique()
    assert all(len(v) == 1 for v in t), "a model has more than one threshold"
    return {m: float(v[0]) for m, v in t.items()}


def metrics_long(df: pd.DataFrame, at_half: bool = False) -> pd.DataFrame:
    thr = thresholds(df)
    rows = []
    for (m, g, c), d in df.groupby(["model", "generator_group", "condition"]):
        t = 0.5 if at_half else thr[m]
        rows.append(dict(model=m, generator_group=g, condition=c, threshold=t,
                         **binary_metrics(d["label"].to_numpy(), d["score"].to_numpy(), t)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ bootstrap
def _ap_acc(y, s, t):
    return average_precision_score(y, s), float(np.mean((s >= t).astype(int) == y))


def paired_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 2025) -> pd.DataFrame:
    """Same stratified draws reused for both models and every condition (per generator).

    Comparisons: full_minus_no_mask (AP, accuracy) per condition; q_minus_original per
    model; and the unweighted mean over unseen generators using the b-th draw of each.
    """
    thr = thresholds(df)
    present = set(df["generator_group"])
    groups = [g for g in GROUPS if g in present] + sorted(present - set(GROUPS))
    ss = np.random.SeedSequence(seed).spawn(len(groups))
    out, per_draw = [], {}
    for gi, g in enumerate(groups):
        d = df[df.generator_group == g]
        ids = sorted(d["image_id"].unique())
        lab = d.drop_duplicates("image_id").set_index("image_id").loc[ids, "label"].to_numpy().astype(int)
        S = {(m, c): d[(d.model == m) & (d.condition == c)].set_index("image_id").loc[ids, "score"].to_numpy()
             for m in MODELS for c in CONDS}
        draws = stratified_bootstrap_indices(lab, n_boot, np.random.default_rng(ss[gi]))
        obs = {k: _ap_acc(lab, s, thr[k[0]]) for k, s in S.items()}
        boot = {k: np.array([_ap_acc(lab[ix], s[ix], thr[k[0]]) for ix in draws]) for k, s in S.items()}
        per_draw[g] = (obs, boot)
        for mi, metric in enumerate(("ap", "accuracy")):
            for c in CONDS:
                o = obs[("full", c)][mi] - obs[("no_mask", c)][mi]
                b = boot[("full", c)][:, mi] - boot[("no_mask", c)][:, mi]
                lo, hi = percentile_interval(b)
                out.append(dict(generator_group=g, comparison="full_minus_no_mask", model="full-no_mask",
                                condition=c, metric=metric, observed=o, lo=lo, hi=hi))
            for m in MODELS:
                for c in CONDS[1:]:
                    o = obs[(m, c)][mi] - obs[(m, "original")][mi]
                    b = boot[(m, c)][:, mi] - boot[(m, "original")][:, mi]
                    lo, hi = percentile_interval(b)
                    out.append(dict(generator_group=g, comparison="q_minus_original", model=m, condition=c,
                                    metric=metric, observed=o, lo=lo, hi=hi))
    unseen = [g for g in DITFAKE_GENERATORS if g in per_draw]
    if len(unseen) == len(DITFAKE_GENERATORS):
        for mi, metric in enumerate(("ap", "accuracy")):
            for c in CONDS:
                o = np.mean([per_draw[g][0][("full", c)][mi] - per_draw[g][0][("no_mask", c)][mi] for g in unseen])
                b = np.mean([per_draw[g][1][("full", c)][:, mi] - per_draw[g][1][("no_mask", c)][:, mi]
                             for g in unseen], axis=0)
                lo, hi = percentile_interval(b)
                out.append(dict(generator_group="unseen_mean", comparison="full_minus_no_mask", model="full-no_mask",
                                condition=c, metric=metric, observed=o, lo=lo, hi=hi))
    return pd.DataFrame(out)


# ------------------------------------------------------------------ flips
def flips(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, g), d in df.groupby(["model", "generator_group"]):
        base = d[d.condition == "original"].set_index("image_id")
        for c in CONDS[1:]:
            q = d[d.condition == c].set_index("image_id").loc[base.index]
            changed = q["prediction"].to_numpy() != base["prediction"].to_numpy()
            correct0 = base["prediction"].to_numpy() == base["label"].to_numpy()
            lab = base["label"].to_numpy()
            rows.append(dict(model=m, generator_group=g, condition=c, n=len(base), flips=int(changed.sum()),
                             correct_to_wrong=int((changed & correct0).sum()),
                             wrong_to_correct=int((changed & ~correct0).sum()),
                             real_to_generated=int((changed & (base["prediction"].to_numpy() == 0)).sum()),
                             generated_to_real=int((changed & (base["prediction"].to_numpy() == 1)).sum()),
                             flips_real_label=int((changed & (lab == 0)).sum()),
                             flips_generated_label=int((changed & (lab == 1)).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": TEXT, "text.color": TEXT,
                         "axes.titlecolor": TEXT, "figure.dpi": 150, "savefig.bbox": "tight"})
    return plt


def fig_learning_curves(runs: dict, frozen: dict | None, out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for m, hist in runs.items():
        ep = [h["epoch"] + 1 for h in hist]
        for ax, key, title in zip(axes, ["train_loss", "val_ce_loss", "val_ap"],
                                  ["Training loss (label-smoothed CE)", "Validation loss (CE)", "Validation AP"]):
            ax.plot(ep, [h[key] for h in hist], lw=2, ms=4, label=LABEL[m], **STYLE[m])
            ax.set_title(title, loc="left"); ax.set_xlabel("epoch")
            _style(ax)
        if frozen:
            be = frozen["models"][m]["epoch"]
            axes[2].scatter([be + 1], [hist[be]["val_ap"]], s=90, facecolor="none", edgecolor=STYLE[m]["color"],
                            linewidth=2, zorder=5)
    axes[2].set_title("Validation AP (ring = selected epoch)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(out); plt.close(fig)


def fig_metric_vs_jpeg(ml: pd.DataFrame, metric: str, out: Path, ylabel: str):
    plt = _plt()
    groups = [g for g in GROUPS if g in set(ml.generator_group)]
    fig, axes = plt.subplots(1, len(groups), figsize=(2.9 * len(groups), 3.0), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), groups):
        for m in MODELS:
            d = ml[(ml.model == m) & (ml.generator_group == g)].set_index("condition").loc[CONDS]
            ax.plot(range(4), d[metric], lw=2, ms=6, label=LABEL[m], **STYLE[m])
            ax.annotate(f"{d[metric].iloc[-1]:.2f}", (3, d[metric].iloc[-1]), xytext=(6, 5 if m == "full" else -5),
                        textcoords="offset points", va="center", fontsize=7, color=TEXT2)
        ax.set_xticks(range(4), ["orig", "Q95", "Q75", "Q50"])
        ax.set_title(SHORT[g] + (" (seen)" if g == "progan" else ""), loc="left")
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.savefig(out); plt.close(fig)


def fig_confusions(ml: pd.DataFrame, condition: str, out: Path):
    plt = _plt()
    groups = [g for g in GROUPS if g in set(ml.generator_group)]
    fig, axes = plt.subplots(2, len(groups), figsize=(2.6 * len(groups), 5.0))
    axes = np.atleast_2d(axes)
    for i, m in enumerate(MODELS):
        for j, g in enumerate(groups):
            r = ml[(ml.model == m) & (ml.generator_group == g) & (ml.condition == condition)].iloc[0]
            cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            ax = axes[i, j]
            ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for (a, b), v in np.ndenumerate(cm):
                frac = v / cm[a].sum()
                ax.text(b, a, f"{v}\n({frac:.0%})", ha="center", va="center", fontsize=8,
                        color="white" if frac > 0.6 else TEXT)
            ax.set_xticks([0, 1], ["real", "generated"]); ax.set_yticks([0, 1], ["real", "generated"])
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(SHORT[g], loc="left")
            if j == 0:
                ax.set_ylabel(f"{LABEL[m]}\ntrue")
            if i == 1:
                ax.set_xlabel("predicted")
    fig.suptitle(f"Confusion matrices at frozen thresholds — {condition}", x=0.01, ha="left", fontsize=10)
    fig.savefig(out); plt.close(fig)


def fig_forest(bs: pd.DataFrame, out: Path, n_boot: int = 2000):
    plt = _plt()
    d = bs[(bs.comparison == "full_minus_no_mask") & (bs.metric == "ap")]
    order = [g for g in ["progan", *DITFAKE_GENERATORS, "unseen_mean"] if g in set(d.generator_group)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.0), sharey=True, sharex=True)
    for ax, c in zip(axes, CONDS):
        dc = d[d.condition == c].set_index("generator_group").loc[order]
        y = np.arange(len(order))[::-1]
        ax.axvline(0, color="#999999", lw=1)
        ax.errorbar(dc["observed"] * 100, y, xerr=[(dc["observed"] - dc["lo"]) * 100, (dc["hi"] - dc["observed"]) * 100],
                    fmt="o", color=TEXT, ecolor="#666666", elinewidth=1.5, capsize=3, ms=5)
        ax.set_yticks(y, [SHORT.get(g, "Unseen mean (3)") for g in order])
        ax.set_title({"original": "Original files", "q95": "JPEG Q95", "q75": "JPEG Q75", "q50": "JPEG Q50"}[c], loc="left")
        ax.set_xlabel("ΔAP (pp)")
        _style(ax); ax.xaxis.grid(True, color=GRID); ax.yaxis.grid(False)
    fig.suptitle("AP difference, full − no_mask (percentage points; right of 0 favours masking)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.text(0.01, -0.04, f"Points: observed difference. Bars: 2.5–97.5th percentile of {n_boot:,} paired label-stratified "
             "bootstrap draws (seed 2025), same draws for both models.", color=TEXT2, fontsize=8)
    fig.savefig(out); plt.close(fig)


def fig_score_hist(df: pd.DataFrame, out: Path):
    plt = _plt()
    thr = thresholds(df)
    groups = [g for g in GROUPS if g in set(df.generator_group)]
    fig, axes = plt.subplots(len(MODELS) * 2, len(groups), figsize=(2.8 * len(groups), 7.4), sharex=True)
    bins = np.linspace(0, 1, 26)
    for i, m in enumerate(MODELS):
        for k, c in enumerate(["original", "q50"]):
            for j, g in enumerate(groups):
                ax = axes[2 * i + k, j]
                d = df[(df.model == m) & (df.generator_group == g) & (df.condition == c)]
                ax.hist(d[d.label == 0].score, bins=bins, color="#7a7a7a", alpha=0.75, label="real")
                ax.hist(d[d.label == 1].score, bins=bins, color=STYLE[m]["color"], alpha=0.65, label="generated",
                        histtype="stepfilled")
                ax.axvline(thr[m], color=TEXT, lw=1.2, ls=":")
                _style(ax)
                if 2 * i + k == 0:
                    ax.set_title(SHORT[g], loc="left")
                if j == 0:
                    ax.set_ylabel(f"{'A' if m == 'full' else 'B'} · {c}\ncount")
    axes[-1, 0].set_xlabel("generated-image score")
    axes[0, 0].legend(frameon=False, fontsize=7)
    axes[2, 0].legend(frameon=False, fontsize=7)
    fig.text(0.01, -0.02, "Dotted line: each model's frozen validation threshold.", color=TEXT2, fontsize=8)
    fig.savefig(out); plt.close(fig)


def fig_failure_gallery(df: pd.DataFrame, out: Path, n: int = 8):
    """Images correct on the original but wrong at Q50 (A model), with score tracks. PRIVATE."""
    from PIL import Image
    from .dataset import read_manifest
    from .transforms import EvalTransform
    plt = _plt()
    man = {r["image_id"]: r for r in read_manifest(MANIFESTS / "test.csv")}
    w = join_predictions(df)
    cand = w[(w["prediction|full|original"] == w["label"]) & (w["prediction|full|q50"] != w["label"])]
    cand = cand.assign(delta=(cand["score|full|q50"] - cand["score|full|original"]).abs()).sort_values("delta", ascending=False)
    pick = []
    for g in [*DITFAKE_GENERATORS, "progan"]:  # spread across groups, deterministic order
        pick += cand[cand.generator_group == g].head(2).image_id.tolist()
    pick = pick[:n]
    if not pick:
        return []
    ev = EvalTransform()
    fig, axes = plt.subplots(2, len(pick), figsize=(2.1 * len(pick), 4.4))
    axes = np.atleast_2d(axes).reshape(2, -1)
    thr = thresholds(df)
    for j, iid in enumerate(pick):
        r = man[iid]
        img = Image.open(IMAGES / r["relative_path"]).convert("RGB")
        axes[0, j].imshow(ev(img).permute(1, 2, 0).numpy()); axes[0, j].axis("off")
        axes[0, j].set_title(f"{SHORT[r['generator_group']]}\n{'generated' if r['label'] else 'real'}", fontsize=7, loc="left")
        ax = axes[1, j]
        row = w[w.image_id == iid].iloc[0]
        for m in MODELS:
            ax.plot(range(4), [row[f"score|{m}|{c}"] for c in CONDS], lw=1.5, ms=4, **STYLE[m])
            ax.axhline(thr[m], color=STYLE[m]["color"], lw=0.8, ls=":")
        ax.set_ylim(-0.02, 1.02); ax.set_xticks(range(4), ["o", "95", "75", "50"]); _style(ax)
    fig.text(0.01, -0.02, "Top: exact 256×256 centre crop. Bottom: score by condition (blue A, orange B; dotted = threshold).",
             color=TEXT2, fontsize=8)
    fig.savefig(out); plt.close(fig)
    return pick


# ------------------------------------------------------------------ tables
def md_table(df: pd.DataFrame, floatfmt=".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = [format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build(log=print, n_boot: int = 2000):
    tables, figs = REPORTS / "tables", REPORTS / "figures"
    tables.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((RUNS / "frozen.json").read_text())
    df = load_predictions()
    ml = metrics_long(df); ml.to_csv(tables / "metrics_long.csv", index=False)
    mh = metrics_long(df, at_half=True); mh.to_csv(tables / "metrics_long_threshold_0p5.csv", index=False)
    bs = paired_bootstrap(df, n_boot=n_boot); bs.to_csv(tables / "bootstrap.csv", index=False)
    fl = flips(df); fl.to_csv(tables / "flips.csv", index=False)
    unseen = (ml[ml.generator_group.isin(DITFAKE_GENERATORS)].groupby(["model", "condition"])["ap"].mean()
              .unstack().loc[MODELS, CONDS])
    unseen.to_csv(tables / "unseen_mean_ap.csv")
    runs = {m: [json.loads(l) for l in (RUNS / frozen["models"][m]["run_id"] / "metrics.jsonl").read_text().splitlines()]
            for m in MODELS}
    fig_learning_curves(runs, frozen, figs / "learning_curves.png")
    fig_metric_vs_jpeg(ml, "ap", figs / "ap_vs_jpeg.png", "average precision")
    fig_metric_vs_jpeg(ml, "accuracy", figs / "accuracy_vs_jpeg.png", "accuracy at frozen threshold")
    fig_confusions(ml, "original", figs / "confusion_original.png")
    fig_confusions(ml, "q50", figs / "confusion_q50.png")
    fig_forest(bs, figs / "forest_ap_diff.png", n_boot)
    fig_score_hist(df, figs / "score_hist.png")
    priv = REPORTS / "private"; priv.mkdir(exist_ok=True)
    gallery = fig_failure_gallery(df, priv / "failure_gallery.png")
    res = dict(n_predictions=len(df), thresholds=thresholds(df), gallery_ids=gallery,
               primary=bs[(bs.comparison == "full_minus_no_mask") & (bs.metric == "ap") & (bs.condition == "original")]
               .to_dict(orient="records"))
    (REPORTS / "results.json").write_text(json.dumps(res, indent=2, default=float))
    log(f"report: {len(df)} prediction rows, tables in {tables}, figures in {figs}")
    return res


def main():
    build(log=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
