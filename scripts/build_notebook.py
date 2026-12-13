"""Write notebooks/walkthrough.ipynb: small numbered cells that read existing artifacts only.

The notebook never trains or re-runs the locked evaluation; all logic lives in src/safe_oel.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s))


def code(s):
    cells.append(nbf.v4.new_code_cell(s))


md("# SAFE under compression — walkthrough\n\nEach numbered cell reads saved artifacts (manifests, frozen checkpoints, "
   "predictions). Nothing here trains a model or re-scores the test set. Dataset images are shown locally only; do not "
   "publish this notebook with outputs.")
code("""# 1. Setup: import the project package (all logic lives in src/safe_oel)
import sys, json, os
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / 'src'))
os.chdir(ROOT)
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
from PIL import Image
from safe_oel.dataset import read_manifest
from safe_oel.paths import IMAGES
print('project root:', ROOT)""")
code("""# 2. Data composition (audited counts, not design targets)
audit = json.load(open('manifests/audit.json'))
print('train:', audit['assertions']['train_counts'])
print('val:', audit['assertions']['val_counts'])
print('test:', audit['assertions']['test_counts'])
print('shortcut flags:'); [print(' -', f) for f in audit['composition']['shortcut_flags']]""")
code("""# 3. A crop: the detector only ever sees the 256x256 centre crop at test time
from safe_oel.transforms import EvalTransform, center_crop_box
test = read_manifest('manifests/test.csv')
r = next(r for r in test if r['generator_group'] == 'FLUX.1-schnell' and r['label'] == 1)
img = Image.open(IMAGES / r['relative_path']).convert('RGB')
x = EvalTransform()(img)
fig, ax = plt.subplots(1, 2, figsize=(8, 4))
ax[0].imshow(img); l, t, rr, b = center_crop_box(*img.size)
ax[0].add_patch(plt.Rectangle((l, t), 256, 256, fill=False, ec='red', lw=2)); ax[0].set_title(f'source {img.size}')
ax[1].imshow(x.permute(1, 2, 0)); ax[1].set_title('exact 256x256 crop')
[a.axis('off') for a in ax]; plt.show()""")
code("""# 4. A mask: identical shared augmentation for A and B; only A applies RandomMask
from safe_oel.transforms import PairedTrainTransform
train = read_manifest('manifests/train.csv')
tr = train[0]; timg = Image.open(IMAGES / tr['relative_path']).convert('RGB')
A, B = PairedTrainTransform('full', 42), PairedTrainTransform('no_mask', 42)
# find an epoch where the p=0.5 mask fires for this image
ep = next(e for e in range(20) if not torch.equal(A(timg, e, tr['image_id']), A.pre_mask(timg, e, tr['image_id'])))
pre = A.pre_mask(timg, ep, tr['image_id'])
assert torch.equal(pre, B.pre_mask(timg, ep, tr['image_id']))
fig, ax = plt.subplots(1, 3, figsize=(10, 3.5))
for a, (t_, ttl) in zip(ax, [(pre, 'shared augmentation (A = B)'), (A(timg, ep, tr['image_id']), 'A: after RandomMask'),
                            (B(timg, ep, tr['image_id']), 'B: identity')]):
    a.imshow(t_.permute(1, 2, 0)); a.set_title(ttl, fontsize=9); a.axis('off')
plt.show()""")
code("""# 5. The real HH map from the frozen model's own forward path (an input feature, not a tampering map)
from safe_oel.inference import load_frozen, hh_map
models = load_frozen('cuda' if torch.cuda.is_available() else 'cpu')
hh = hh_map(models['full']['model'], x).abs().mean(0).numpy()
plt.imshow(np.clip(hh / np.percentile(hh, 99.5), 0, 1), cmap='gray'); plt.axis('off')
plt.title('|HH| detail band (display-scaled)'); plt.show()""")
code("""# 6. A prediction: the same module the evaluation and demo use
from safe_oel.inference import score_image
rows = score_image(models, img)
pd.DataFrame(rows)""")
code("""# 7. Parity: these scores equal the locked evaluation table for this image
pred = pd.read_csv('runs/eval/predictions.csv', float_precision='round_trip')
p = pred[pred.image_id == r['image_id']].set_index(['condition', 'model'])['score']
mine = pd.DataFrame(rows).set_index(['condition', 'model'])['score']
print('max |difference| vs locked evaluation:', float((p - mine).abs().max()))""")
code("""# 8. A confusion matrix (rows true, columns predicted, order [real, generated])
ml = pd.read_csv('reports/tables/metrics_long.csv')
c = ml[(ml.model == 'full') & (ml.generator_group == 'FLUX.1-schnell') & (ml.condition == 'original')].iloc[0]
print(pd.DataFrame([[c.tn, c.fp], [c.fn, c.tp]], index=['true real', 'true generated'], columns=['pred real', 'pred generated']))""")
code("""# 9. The masking comparison: full minus no_mask AP, paired bootstrap 95% intervals
bs = pd.read_csv('reports/tables/bootstrap.csv')
prim = bs[(bs.comparison == 'full_minus_no_mask') & (bs.metric == 'ap')]
prim.assign(observed_pp=prim.observed * 100, lo_pp=prim.lo * 100, hi_pp=prim.hi * 100)[
    ['generator_group', 'condition', 'observed_pp', 'lo_pp', 'hi_pp']]""")
code("""# 10. A compression failure: correct on the original file, wrong after JPEG Q50 (model A)
res = json.load(open('reports/results.json'))
if res['gallery_ids']:
    fid = res['gallery_ids'][0]
    f = pred[(pred.image_id == fid)].pivot(index='condition', columns='model', values='score').loc[['original', 'q95', 'q75', 'q50']]
    print(f); print('thresholds:', res['thresholds'])
else:
    print('No correct-to-wrong Q50 flip occurred for model A.')""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = ROOT / "notebooks" / "walkthrough.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print(out)
