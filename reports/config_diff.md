# Configuration diff: A (full) vs B (no_mask)

43 fields compared; 4 differ.

| field | A_full | B_no_mask |
|---|---|---|
| config.run_id | `A_full` | `B_no_mask` |
| config.variant | `full` | `no_mask` |
| ident.code_digest | `41d8c6599ae30b3611515bdf622b9377ad7178577f4febe332962d4c6c848645` | `cab35805d850446368df89d79d0b27abfebc468f47dd194215d549af6c45a6eb` |
| ident.config_hash | `e48a5199c4d9347b8359ddceb7c3818b5ff6c92100b2c0c7cbcee51b99f6c178` | `cb0f7823dbc146739d1e60fd46025453bc6d3b992710f05376f4799b1b6beabf` |

Identical fields include: `config.accum`, `config.betas`, `config.blr`, `config.cutmix`, `config.effective_batch`, `config.ema`, `config.epochs`, `config.eps`, `config.eval_batch`, `config.input_size`, `config.microbatch`, `config.min_lr`, `config.mixup`, `config.num_workers`, `config.peak_lr`, `config.pin_memory`, `config.precision`, `config.pretrained`, `config.seed`, `config.smoothing`, `config.train_manifest`, `config.val_manifest`, `config.warmup_epochs`, `config.weight_decay`, `determinism.cublas_workspace`, `determinism.cudnn_allow_tf32`, `determinism.cudnn_benchmark`, `determinism.cudnn_deterministic`, `determinism.matmul_allow_tf32`, `determinism.seed`, `determinism.use_deterministic_algorithms`, `ident.fixture`, `ident.init_checksum`, `ident.max_groups_per_epoch`, `ident.n_train`, `ident.n_val`, `ident.train_manifest_sha256`, `ident.val_manifest_sha256`, `torch`


`ident.code_digest` covers every module in src/safe_oel, including report/audit/CLI code edited while run A trained. The training-path files (train, dataset, transforms, upstream adapter, metrics, paths, configs and the four upstream files) were hashed when run A started (runs/training_path_sha256_at_A_start.txt): **all unchanged**, so both runs executed identical training code.

**Verdict:** only the switch (and the hash that covers it) differs.
