# Upstream provenance

**Official SAFE implementation**: <https://github.com/Ouxiang-Li/SAFE>, checked out detached at
`4e998724651b227def64f5be0cd60c0aa1552c35` (commit message “Fix typo in paper title in README.md”) into
`third_party/SAFE/`. That is the pinned revision from the brief, so no fallback revision was needed. License:
**Apache License 2.0** (`third_party/SAFE/LICENSE`). Upstream files are **unmodified**. Copyright and attribution
notices stay in place (several files carry the Meta Platforms header inherited from ConvNeXt/BEiT code).

Paper: Ouxiang Li, Jiayin Cai, Yanbin Hao, Xiaolong Jiang, Yao Hu, Fuli Feng. *Improving Synthetic Image Detection
Towards Generalization: An Image Transformation Perspective*. KDD 2025 (ADS track). arXiv:2408.06741.

## Files used and their SHA-256

| File | SHA-256 |
|---|---|
| `models/resnet.py` | f0d3956e8586f0c122a06f2b674799f21b82d65690b3460b06e15679ae7be528 |
| `data/datasets.py` | 416066dc7bdb9a9bf9b002524673c4bd20c98ee44b6fea41046eb00041be5c62 |
| `utils.py` | fd472d8dbc4fffd1b950ccb63dbf975a1d29d0674b134314191fe75fad886fe1 |
| `optim_factory.py` | af7ccddc1baebfcae52c2ed9739c38a2f0d237ddb33b744ecb45983163aaf4b3 |
| `main_finetune.py` (read, not executed) | c4f7632067add50697a5001df97cdbe0333ec0d1637112b59af41c169e43cfe4 |
| `engine_finetune.py` (read, not executed) | 7c807dcd77efbe2fc0ce5b4099cd7d58fec7a8b641f1cfd763f7a737941fc7f8 |
| `scripts/train.sh` (read, not executed) | 5bc50f60ee51c78b3c3ecec20dba4d1c62c6a8913fcf66a0c878b3b43e79364f |
| `LICENSE` | c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4 |
| `checkpoint/checkpoint-best.pth` (official weights, sanity check only) | b3f5ecfb46a154ed553aaaf4bf3ba59182310726ddb0cbb1fe42bd0e22d2f20e |

## What is reused, and how

`src/safe_oel/upstream.py` loads upstream files **by file path** under private module names
(`safe_upstream_resnet`, `safe_upstream_datasets`, `safe_upstream_utils`, `safe_upstream_optim_factory`). A stray
`import models` or `import data` therefore can't pick up a different ResNet or dataset package.

| Upstream object | Used for |
|---|---|
| `models.resnet.resnet50(pretrained=False, num_classes=2)` | The model: DWT (bior1.3, symmetric, HH band `Yh[0][:,:,2]`, resized to the crop size) followed by conv1, two Bottleneck stages and a 512→2 head. 1,438,274 trainable parameters, verified by test. |
| `data.datasets.Get_Transforms(args)` with `transform_mode='crop'` | The training and evaluation transform objects, with upstream order and defaults. |
| `data.datasets.RandomMask` | Masking in variant A (ratio U(0, 0.75), patch 16, p 0.5). |
| `optim_factory.get_parameter_groups` | Weight-decay and no-decay groups. |
| `utils.adjust_learning_rate` | Linear warm-up followed by half-cycle cosine, evaluated at a fractional epoch. |
| `timm.loss.LabelSmoothingCrossEntropy(0.1)` | The loss, with the same import as `main_finetune.py`. |

## Student-side differences, all in `src/safe_oel`

1. **Single-process driver** (`train.py`) replaces `main_finetune.py` and `engine_finetune.py`. Upstream assumes four
   processes (`torch.distributed.launch --nproc_per_node 4`) and gathers evaluation outputs with
   `dist.all_gather`.
2. **Effective batch 128 = 32 × 4 accumulation × 1 GPU** (upstream: 32 per GPU × 4 GPUs). Peak LR follows the
   upstream `blr` rule: 0.01 × 128/256 = 0.005.
3. **No sample dropped.** Each epoch runs 156 groups of 128 plus a final group of 32 (157 steps). Each microbatch
   loss is scaled by microbatch size / actual group size. Upstream uses `drop_last=True`.
4. **Manifest-backed datasets.** These replace upstream's single-root `num_train` slicing of sorted lists, which can
   miss whole classes.
5. **Strict PIL.** `data/datasets.py` sets `ImageFile.LOAD_TRUNCATED_IMAGES = True` when imported. The adapter
   resets it to `False` straight away, and the strict loader asserts it.
6. **Paired, per-sample-seeded augmentation.** The upstream transform objects are called inside isolated RNG
   contexts (`transforms.py`). Variant B swaps only the final `RandomMask` for identity.
7. **Model selection by validation AP**, with a frozen balanced-accuracy threshold. Upstream selects by accuracy
   at 0.5.
8. **Environment**: Python 3.10.12, torch 2.8.0+cu126 / torchvision 0.23.0 (upstream README: Python 3.9, torch
   2.2.1 / torchvision 0.17.1). The exact lock is in `env/requirements.lock`.

## Datasets (pinned revisions)

| Dataset | Revision | License / terms | Files used |
|---|---|---|---|
| `sywang/CNNDetection` (Hugging Face) | `f287cf3c3e92ca2e5451ce200bab8b6f5e0175b2` | CC BY-NC-SA 4.0 (card); original CNNDetection terms (Wang et al., CVPR 2020) | `progan_val.zip` (830,792,545 B, sha256 7bce9385…f002, verified), `progan_testset.zip` (834,177,578 B, sha256 206c39e2…7d8b, verified), `progan_train.7z.001–007` (74,924,002,876 B total, accessed by verified byte range, see below) |
| `lioooox/DiTFake` (Hugging Face) | `66105473704c6ebcc03cb971322bb95f04c7bdc4` | Apache-2.0 (card). Real images are MS-COCO val2014 (COCO terms of use) | `DiTFake/test/{FLUX.1-schnell, PixArt-Sigma-XL-2-1024-MS, stable-diffusion-3-medium-diffusers}/{0_real,1_fake}` |

LSUN real images (inside CNNDetection) are subject to the LSUN terms, ProGAN images to the CNNDetection release
terms, and COCO images to the COCO terms. Dataset images are **private by default** and are never published by this
project.

### Accessing ProGAN training images without the full download

`7z l -slt` was run on sparse placeholder volumes that hold only the real header bytes
(`scripts/verify_7z_structure.py`, output `data/meta/progan_train_7z_listing.txt`). It shows a single member,
`progan_train.zip`, stored with **Method = Copy** (no compression): 74,924,002,746 bytes, CRC 155BF391, at byte 32 of the
concatenated volumes. The start-header and next-header CRCs were verified as well.

Peak space for the standard route would be 69.8 GiB of volumes plus 69.8 GiB of extracted ZIP, which exceeds the free
space once the 30 GiB reserve is kept. So `src/safe_oel/remote.py` treats the inner ZIP as a byte range of the
concatenated volumes:

1. Read the ZIP central directory over HTTP ranges: 720,179 entries, 74.8 MB fetched. Saved to
   `data/meta/progan_train_members.csv`.
2. Select members by the frozen rank rule.
3. Fetch only those members. Each one is decompressed and checked against the central directory's CRC-32 and size.

Retained bytes are the original member bytes, SHA-256-recorded in the manifest.

**Deviation:** the 7z container's overall CRC (155BF391) can't be checked without downloading all 74.9 GB, so the
per-member CRC-32 plus SHA-256 of every retained file stands in for whole-archive validation.
