"""Tiny FIXTURE save/resume test on CPU: resumed training equals uninterrupted training."""
import json

import torch

from safe_oel.train import train, state_checksum


def _run(fixture_set, run_dir, epochs):
    root, rows = fixture_set
    ov = dict(microbatch=4, accum=2, num_workers=0, eval_batch=4, epochs=3, pin_memory=False,
              train_manifest=str(root / "train.csv"), val_manifest=str(root / "val.csv"))
    return train("full", run_dir, overrides=ov, train_rows=rows["train"], val_rows=rows["val"],
                 max_epochs=epochs, device="cpu", image_root=root / "images", fixture=True, log=lambda s: None)


def test_resume_matches_uninterrupted(fixture_set, tmp_path):
    _, m_full = _run(fixture_set, tmp_path / "runs" / "straight", 3)
    _run(fixture_set, tmp_path / "runs" / "resumed", 2)
    _, m_res = _run(fixture_set, tmp_path / "runs" / "resumed", 3)  # resumes after epoch 1
    assert state_checksum(m_full.state_dict()) == state_checksum(m_res.state_dict())
    h1 = [json.loads(l) for l in (tmp_path / "runs" / "straight" / "metrics.jsonl").read_text().splitlines()]
    h2 = [json.loads(l) for l in (tmp_path / "runs" / "resumed" / "metrics.jsonl").read_text().splitlines()]
    assert [r["train_loss"] for r in h1] == [r["train_loss"] for r in h2]
    assert (tmp_path / "runs" / "straight" / "best_weights.pt").exists()
    ck = torch.load(tmp_path / "runs" / "straight" / "last.pt", weights_only=True)
    assert ck["state"]["global_step"] == 3 * 2  # 16 train rows / (4*2) = 2 steps per epoch
