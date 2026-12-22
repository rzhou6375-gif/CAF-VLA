# CAF-VLA

CAF-VLA trains a vision-language-action policy and a fast arm residual controller. It evaluates MimicGen and RoboCasa with paired episode seeds, a fixed execution horizon of eight, and separate development, confirmation and locked test pools.

## Setup

Production runs require Linux, Bash, Git, uv, a CUDA 12.9 compatible driver, EGL and at least 16 GiB of shared memory. Each host needs a multiple of eight visible GPUs and shared storage supporting exclusive file creation and atomic renames. Budget 3 TB for the full experiment and reserve local space for staged checkpoints. Run all commands at the repository root.

```bash
bash scripts/setup_uv.sh
bash scripts/run_pipeline.sh --gpus 8 --plan
```

The installer places managed interpreters in `.uv_python`, caches in `.uv_cache`, and source checkouts in `third_party`. It installs train, mg and rc by default. Use `bash scripts/setup_uv.sh --track-c` to include rua. The readiness stamp records resolved packages, Git revisions and the CUDA build. Production uses PyTorch 2.8.0 and torchvision 0.23.0 with cu129. Set `REQUIRE_GPU_PREFLIGHT=1` to require a GPU during installation. For a partial installation use `SETUP_ENVS=train,mg bash scripts/setup_uv.sh`.

| Environment | Workload | Key dependencies |
| --- | --- | --- |
| `.venv_train` | Pack scoring, training, feature extraction | NumPy 1.26, DeepSpeed, [CSDW](https://github.com/seen-e/CSDW) |
| `.venv_mg` | MimicGen rendering, evaluation, diagnostics | MuJoCo 2.3.2 |
| `.venv_rc` | [RoboCasa v0.2](https://github.com/robocasa/robocasa/tree/v0.2) replay and evaluation | NumPy 1.23.3, Numba 0.56.4, MuJoCo 3.2.6 |
| `.venv_rua` | Track C client and SAM3 | Python 3.11, MuJoCo 3.3.1, vLLM client dependencies |

## Data and launch

Supply `HF_TOKEN` through the job's secret manager. The default launcher requires read access to the source datasets and write access to the private dataset `ZHOURU1/CAF-VLA-runs`. It checks the destination's privacy before upload. Use a unique run tag for each experiment.

```bash
bash scripts/run_pipeline.sh --gpus 8 --run-tag full
bash scripts/run_pipeline.sh --gpus 16 --run-tag kitchen-subset --rc-mode rc10
bash scripts/run_pipeline.sh --gpus 32 --run-tag kitchen-weighted --rc-include-csdw
bash scripts/run_pipeline.sh --gpus 8 --run-tag mg --mg-only --local-only
```

Launch the same command on each host. Set `ARNOLD_ID` to the zero-based node rank and `ARNOLD_WORKER_NUM` to the node count. The GPU count is the total across nodes. Use identical paths on every node. Repeating a command resumes the same run after checking its code and configuration fingerprint.

The pipeline fetches only `raw_datasets/**` from `ZHOURU1/CAF-VLA` and validates the file manifest. Mount an existing dataset at `DATA/CAF-VLA` with `raw_datasets/manifest_sha256.json` beneath it. A broken link stops launch. Model assets and ResNet-18 weights also live under `DATA`. To prepare inputs separately, run the following command.

```bash
.venv_train/bin/python -m scripts.download_assets --skip-rua --kitchen third_party/robocasa/robocasa/models/assets
```

Online preparation verifies model shards against the LFS hashes at the downloaded revision. Use `--offline-assets` to check existing assets against their local `verified_model_sha256.json` when present. Use `--local-only` to disable results delivery. These controls are independent. The launcher stages network checkpoints through `nastk cp`. Set `CAF_NAS_PREFIXES` for custom mounts and `CAF_LOCAL_CKPT_DIR` for local storage. Active readers pin entries for the lifetime of the process. A full cache with no safe eviction candidate stops staging.

### Single-GPU smoke run

```bash
bash scripts/run_pipeline.sh --smoke --gpus 1 --run-tag check
```

This run uses `smoke-check` for local and private remote outputs. It verifies assets, prepares Stack_D1 and CloseDrawer, scores both packs, and resumes each two-update Stage 1 job after the first update. To reduce optimizer memory it freezes the language model in BF16 while training the full vision tower and action head. The run builds caches, trains CAF-VLA, A2C2 and SPINDLE, evaluates one episode per policy and task from the independent smoke pool, and verifies private delivery. Smoke checkpoints are ineligible for locked evaluation. The run still requires a BF16-capable GPU, the real datasets and enough storage for full task packs and checkpoints.

For older drivers export `CAF_TORCH_CUDA` before both setup and smoke launch. The cu126 and cu128 builds use PyTorch 2.8.0. The explicit cu124 option selects PyTorch 2.6.0 and torchvision 0.21.0. Track C requires cu129.

## Experiment protocol

- The pipeline checks command arguments and EGL, replays all 1,200 human demonstrations for paired base control, builds read-only RGB packs (requiring hardware EGL during pack rendering), fits B1 on low-regime unsaturated commands and binds official CSDW weights to the manifest.
- The default kitchen benchmark uses all 24 atomic tasks. The reduced ten-task subset is defined by `RC10_TASKS` in `caf_vla/robocasa_adapter.py`. Full 12D mobile-manipulation control (`--rc-action-mode 12d`) is the default; fixed-base 7D remains selectable via `--rc-action-mode 7d`. In 12D mode, base-drive steps (`u[11] > 0`) are strictly gated across all five controllers (`spindle`, `a2c2`, `vla_motion_track`, `space_style`, `caf_vla`) and excluded from offline B1/EM, Stage-2 residual, and A2C2 arm fitting.
- Stage 1 trains the full vision backbone with an 11D state and a fresh DiT-B action head. It exports a single raw BF16 Final. The 48 MimicGen jobs use 6,000 to 16,000 updates. Kitchen training uses five jobs (including CSDW by default; disable via `--no-rc-include-csdw`). All use 75,000 updates unless explicitly changed with `--rc-steps`. The global batch stays at 64 across two- and four-GPU slots. Full-parameter 2-GPU ZeRO-2 requires >= 48 GB VRAM per GPU (or 4-GPU ZeRO-2).
- Stage 2 uses FP32 and disables TF32, with fused CUDA AdamW and automatic RAM/HBM wrist-cache promotion (`<= 12 GiB` `.npy`). Kitchen runs take 75,000 updates for CAF-VLA (`--rc-fast-steps 75000`, with RAM preloading enabled across staged parallel cache waves) and 200,000 for A2C2. Training defaults to `WANDB_MODE=offline` (gracefully falling back to JSONL when `wandb` is absent). The pilot evaluates six candidates (`Base`, `Dynamic`, `Role`, `V6`, `Drop`, `V5`) on six development tasks. Selection follows the fixed priority in `scripts/run_pipeline.py` within six successes of the best eligible Final across 300 trials, with no loss on at least four tasks.
- Baselines and ablations use seed 42 (`caf_stale` freezes the anchor wrist view while retaining live proprioception; `cmd_fresh` runs an isomorphic `m=8` `FastCompensator` trained on `cmd_pred` targets to test H4). The selected controller uses seeds 42, 43 and 44. Six MimicGen tasks share a seed-42 slow backbone across controller seeds while Core-6 and RC24 use independent slow checkpoints; `summary.json` reports both `paired_95_caf42_minus_method` and `paired_95_fixed_models_seedmean_minus_method` plus explicit `seed_scope` and `stale_ablation_scope`. The main table evaluates Final weights only on Locked Blind-50 (`--train-only` executes zero-EGL training directly from pre-materialized `packs/` without requiring raw HDF5s or kitchen zips, training Stage-1 slow models, all six Pilot candidates on `CORE6_FAST`, offline SPINDLE when `--include-offline-calib-ablation` is set, and full Stage-2/A2C2 when `--champion` is provided; resume on a single EGL GPU with `--eval-deferred --gpus 1` reusing the exact locked `contract.json` provenance and logging summaries to offline WandB).
- Primary calibration rollouts (SPINDLE and SPACE) use RoboCasa `obj_instance_split="A"` and training kitchen layouts (`CALIBRATION_LAYOUTS`), strictly disjoint from Locked Blind-50 (`obj_instance_split="B"`, `TEST_LAYOUTS`). Pass `--include-offline-calib-ablation` (or `--offline_pack_only` in `spindle.py` and `--space_offline_b1_init` in `eval_parallel.py`) to run matched-budget zero-sim offline calibration ablations alongside Split-A. The five reference-action diagnostics keep demonstrations 100 through 119 separate from the 100 fitting demonstrations. Failure images retain three frames per episode.

## Optional Track C

Add `--track-c` for frozen Fast-RUA-27B-SFT, a dedicated SAM3 GPU, and the zero-context controller. Obtain [SAM3 access](https://huggingface.co/facebook/sam3) before downloading with `--include-sam3`. The controller holds the planned 16-step sequence for eight execution steps and pads missing future motion with zeros. The `.venv_rua` setup check covers the client and SAM3. Its pinned vLLM lacks the required `qwen3_xml` tool parser. Build the dedicated `server` environment in the [Fast-RUA installation guide](https://github.com/roboterax/Fast-RUA/blob/351192a/docs/getting_started/installation.md) and set `CAF_RUA_SERVER_PYTHON` to its absolute Python path. The launcher checks the selected interpreter for `qwen3_xml` before starting services. Without an override, the pipeline checks `.venv_rua/bin/python` and blocks Track C if the parser is unavailable.

Track C starts after the main summary. Missing service prerequisites are recorded in `track_status.json`. Provision the missing dependency and resume the same tag. If SAM3 was previously denied, fetch it separately before resuming.

## Outputs and recovery

Each `work_gpu/<run-tag>` directory contains the run contract, job logs, selection record, results and `summary.json`. The summary checks the complete task, method and seed roster and reports per-task rates and paired bootstrap intervals. `pipeline_state.json` updates every 15 minutes. `DELIVERY_RECEIPT.json` lists verified remote checksums and pending transfers.

Stage 1 publishes one rolling resume slot every 2,000 updates. Saves use `caf_vla_zero2_save.lock` in the host temporary directory, typically `/tmp`. Set `CAF_LOCAL_LOCK_DIR` to a shared host-local directory when multiple containers share a disk. Publication syncs checkpoint files and directories before retiring old states. Enable `--prune-archived-slow` or `CAF_PRUNE_ARCHIVED_SLOW=1` to retire each slow model after its downstream work finishes and its local digest matches the private remote LFS SHA-256. A resumed job needing a retired model restores and verifies its archived copy.

The primary publishes `STATUS.md`, redacted 200-line log tails and completed artifacts every 15 minutes and on exit. Completed logs are redacted and failure images and traces are bundled into `failed_trajectories.tar.gz` per results folder. Interrupted transfers remain under `cluster_queue/pending` for retry. Use a fresh run tag and regenerate packs and caches when upgrading from an earlier manifest or preprocessing format.

## Tests

```bash
.venv_train/bin/python -m pytest -vv tests
.venv_train/bin/python -m scripts.run_pipeline --gpus 32 --plan
```

The deterministic tests use synthetic tensors, recordings and mock transports. Production validation additionally requires the datasets, the simulator environments, model weights and GPU workers.
