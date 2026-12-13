"""Project paths. Everything is resolved relative to the project root."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "SAFE"
DATA = ROOT / "data"
RAW = DATA / "raw"            # downloaded archives (val/test zips)
META = DATA / "meta"          # listings, central directories, revisions
IMAGES = DATA / "images"      # retained original bytes, one file per manifest row
FIXTURES = DATA / "fixtures"  # tiny generated fixtures, never experiment data
MANIFESTS = ROOT / "manifests"
RUNS = ROOT / "runs"
REPORTS = ROOT / "reports"
CONFIGS = ROOT / "configs"
LOGS = ROOT / "logs"

CNNDET_REPO = "sywang/CNNDetection"
CNNDET_REV = "f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2"
DITFAKE_REPO = "lioooox/DiTFake"
DITFAKE_REV = "66105473704c6ebcc03cb971322bb95f04c7bdc4"
SAFE_COMMIT = "4e998724651b227def64f5be0cd60c0aa1552c35"

TRAIN_CLASSES = ("car", "cat", "chair", "horse")
DITFAKE_GENERATORS = ("FLUX.1-schnell", "PixArt-Sigma-XL-2-1024-MS",
                      "stable-diffusion-3-medium-diffusers")
SEED = 42


def hf_url(repo: str, rev: str, path: str) -> str:
    from urllib.parse import quote
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{quote(path)}"
