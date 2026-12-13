import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(scope="session")
def fixture_set(tmp_path_factory):
    """Tiny generated FIXTURE dataset (never experiment data)."""
    from safe_oel.fixtures import make_fixture_set
    root = tmp_path_factory.mktemp("fixtures")
    rows = make_fixture_set(root)
    return root, rows
