#!/usr/bin/env bash
# Assemble public_safe/: code, configs, docs, aggregate tables/figures, license and attribution notes.
# Excludes dataset images, manifests with paths, checkpoints, logs, private galleries. Never publishes anything.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=public_safe
rm -rf "$OUT"; mkdir -p "$OUT/reports"
cp -r src configs tests scripts docs app.py Makefile .gitignore .streamlit "$OUT/"
cp README.md MODEL_CARD.md "$OUT/" 2>/dev/null || true
cp -r reports/figures reports/tables "$OUT/reports/" 2>/dev/null || true
cp reports/report.md reports/pilot.md reports/latency.json "$OUT/reports/" 2>/dev/null || true
[ -f reports/screenshot_demo.png ] && cp reports/screenshot_demo.png "$OUT/reports/"
cp third_party/SAFE/LICENSE "$OUT/LICENSE-SAFE-upstream-Apache-2.0"
cat > "$OUT/ATTRIBUTION.md" <<'TXT'
# Attribution and licenses
- SAFE: Li et al., "Improving Synthetic Image Detection Towards Generalization: An Image Transformation
  Perspective", KDD 2025. Official code https://github.com/Ouxiang-Li/SAFE (Apache-2.0, commit 4e99872), not
  redistributed here; clone it into third_party/SAFE.
- CNNDetection / ForenSynths data: Wang et al., "CNN-generated images are surprisingly easy to spot... for now",
  CVPR 2020 (CC BY-NC-SA 4.0 on the Hugging Face mirror sywang/CNNDetection). Contains LSUN images (LSUN terms).
- DiTFake: Li et al. (Apache-2.0, lioooox/DiTFake), real images from MS-COCO val2014 (COCO terms).
- No dataset images are included in this folder. Aggregate metrics only.
TXT
# safety checks: no images, checkpoints or manifests slipped in
if find "$OUT" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' -o -iname '*.pt' -o -iname '*.pth' -o -name 'train.csv' -o -name 'test.csv' -o -name 'val.csv' \) | grep -q .; then
  echo "refusing: private file types found in $OUT"; exit 2
fi
echo "public_safe/ assembled ($(du -sh $OUT | cut -f1)). Review before sharing; nothing was published."
