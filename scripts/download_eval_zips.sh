#!/usr/bin/env bash
# Resumable download of the standalone ProGAN validation and test ZIPs at the pinned revision.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2
BASE=https://huggingface.co/datasets/sywang/CNNDetection/resolve/$REV
declare -A SHA=(
  [progan_val.zip]=7bce9385bde5407875bb829e321f812db53587e59611e105caf6175cf323f002
  [progan_testset.zip]=206c39e2b12395680c50cc631cfeecc6ca51db0cb1ac543b0a9558e4a11e7d8b
)
for f in progan_val.zip progan_testset.zip; do
  if [ -f "data/raw/$f.verified" ]; then echo "$f already verified"; continue; fi
  curl -sSL --retry 20 --retry-delay 5 --retry-all-errors -C - -o "data/raw/$f.part" "$BASE/$f"
  got=$(sha256sum "data/raw/$f.part" | cut -d' ' -f1)
  if [ "$got" != "${SHA[$f]}" ]; then echo "SHA256 MISMATCH $f: $got"; exit 3; fi
  mv "data/raw/$f.part" "data/raw/$f"
  echo "$got  $f" > "data/raw/$f.verified"
  echo "verified $f $got"
done
