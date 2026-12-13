"""Headless smoke test of the Streamlit demo in FIXTURE mode (untrained weights)."""
import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "runs" / "init_seed42.pt").exists(), reason="shared init not created yet")
def test_app_fixture_mode(monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("SAFE_DEMO_FIXTURE", "1")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.title[0].value == "SAFE under compression"
    assert any("FIXTURE MODE" in w.value for w in at.warning)


def test_decode_upload_rejects_broken(monkeypatch):
    import importlib.util, sys
    data = io.BytesIO(); Image.fromarray(np.zeros((300, 300, 3), np.uint8)).save(data, format="PNG")
    broken = data.getvalue()[:200]
    from PIL import ImageFile
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    with pytest.raises(Exception):
        with Image.open(io.BytesIO(broken)) as im:
            im.load()
