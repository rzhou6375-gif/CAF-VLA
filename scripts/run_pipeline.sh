#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
for _wb_env_f in "$REPO_DIR/.env.wandb" "$REPO_DIR/../.env.wandb"; do
    if [[ -f "$_wb_env_f" && -z "${WANDB_API_KEY:-}" ]]; then
        while IFS= read -r _wb_ln || [[ -n "$_wb_ln" ]]; do
            _wb_ln="${_wb_ln%$'\r'}"
            _wb_ln="${_wb_ln#"${_wb_ln%%[![:space:]]*}"}"
            [[ -z "$_wb_ln" || "$_wb_ln" == \#* ]] && continue
            [[ "$_wb_ln" == export\ * ]] && _wb_ln="${_wb_ln#export }"
            [[ "$_wb_ln" != *=* ]] && continue
            _wb_k="${_wb_ln%%=*}"
            _wb_k="${_wb_k%"${_wb_k##*[![:space:]]}"}"
            _wb_v="${_wb_ln#*=}"
            _wb_v="${_wb_v#\"}" ; _wb_v="${_wb_v%\"}"
            _wb_v="${_wb_v#\'}" ; _wb_v="${_wb_v%\'}"
            if [[ "$_wb_k" =~ ^WANDB_[A-Za-z0-9_]+$ && -z "${!_wb_k:-}" ]]; then
                export "$_wb_k=$_wb_v"
            fi
        done < "$_wb_env_f"
    fi
done
_DEFAULT_WANDB_MODE="offline"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
    _DEFAULT_WANDB_MODE="online"
fi
export WANDB_MODE="${WANDB_MODE:-${_DEFAULT_WANDB_MODE}}"
export CAF_NAS_PREFIXES="${CAF_NAS_PREFIXES:-/mnt/bn/}"
export CAF_REQUIRE_NASTK="${CAF_REQUIRE_NASTK:-1}"
export CAF_STAGE_CKPT="${CAF_STAGE_CKPT:-auto}"
export CAF_LOCAL_CKPT_DIR="${CAF_LOCAL_CKPT_DIR:-/tmp/caf_vla_ckpt_cache}"
export CAF_LOCAL_CKPT_MAX_GB="${CAF_LOCAL_CKPT_MAX_GB:-250}"
export STARVLA_ROOT="$REPO_DIR/third_party/starVLA"
export CAF_TORCH_CUDA="${CAF_TORCH_CUDA:-cu129}"
if [[ -z "${CAF_RUA_SERVER_PYTHON:-}" && -x "$REPO_DIR/.venv_rua/bin/python" ]]; then
    export CAF_RUA_SERVER_PYTHON="$REPO_DIR/.venv_rua/bin/python"
fi
required=(train mg rc)
is_train_only=0
CHECK_ENV_ONLY=0
for arg in "$@"; do
    case "$arg" in
        --mg-only) required=(train mg) ;;
        --track-c) required+=(rua) ;;
        --train-only) is_train_only=1 ;;
        --check-env) CHECK_ENV_ONLY=1 ;;
    esac
done
if [[ "$is_train_only" == "1" ]]; then
    required=(train)
    export CAF_SKIP_EGL_ENV=1
else
    if [[ -n "${__EGL_VENDOR_LIBRARY_FILENAMES:-}" ]]; then
        _all_egl_ok=1
        _egl_cnt=0
        IFS=':' read -r -a _egl_parts <<< "${__EGL_VENDOR_LIBRARY_FILENAMES}"
        for _ep in "${_egl_parts[@]}"; do
            if [[ -n "${_ep}" ]]; then
                _egl_cnt=$((_egl_cnt + 1))
                if [[ ! -f "${_ep}" ]]; then
                    _all_egl_ok=0
                    break
                fi
            fi
        done
        if [[ "${_all_egl_ok}" != "1" || "${_egl_cnt}" -eq 0 ]]; then
            unset __EGL_VENDOR_LIBRARY_FILENAMES
        fi
    fi
    if [[ -x "$REPO_DIR/.venv_train/bin/python" ]]; then
        _egl_probe="$("$REPO_DIR/.venv_train/bin/python" -c "import os, pathlib; from scripts.cluster import resolve_egl_vendor_info; p, b = resolve_egl_vendor_info(); ok = bool(p) and all(pathlib.Path(x).is_file() for x in p.split(os.pathsep) if x); print(b + '|' + (p if ok else ''))" 2>/dev/null || true)"
        if [[ -n "$_egl_probe" ]]; then
            _egl_backend="${_egl_probe%%|*}"
            _egl_vendor="${_egl_probe#*|}"
            if [[ -n "$_egl_vendor" ]]; then
                export __EGL_VENDOR_LIBRARY_FILENAMES="$_egl_vendor"
                if [[ "$_egl_backend" == "mesa" ]]; then
                    export EGL_PLATFORM="surfaceless"
                    export LIBGL_ALWAYS_SOFTWARE="1"
                    export LP_NUM_THREADS="${LP_NUM_THREADS:-4}"
                fi
            fi
        fi
    fi
fi
if [[ "${CAF_PRUNE_ARCHIVED_SLOW:-0}" == 1 ]]; then
    if [[ " $* " != *" --prune-archived-slow "* && " $* " != *" --local-only "* && " $* " != *" --check-env "* ]]; then
        set -- "$@" --prune-archived-slow
    fi
fi
unset PYTHONPATH
if [[ "$is_train_only" != "1" && "${LIBGL_ALWAYS_SOFTWARE:-0}" == "1" && -d "$REPO_DIR/scripts/_mesa_compat" ]]; then
    export PYTHONPATH="$REPO_DIR/scripts/_mesa_compat"
fi
if [[ -L DATA/CAF-VLA && ! -e DATA/CAF-VLA ]]; then
    echo "Broken DATA/CAF-VLA symlink. Repair the mount before launch." >&2
    exit 1
fi
for env in "${required[@]}"; do
    dir="$REPO_DIR/.venv_$env"
    [[ -f "$dir/.caf_uv_ready.json" ]] || { echo "Run bash scripts/setup_uv.sh for $env" >&2; exit 1; }
    "$dir/bin/python" - "$dir/.caf_uv_ready.json" <<'PY'
import hashlib, importlib.metadata, json, os, pathlib, subprocess, sys
from scripts.egl_preflight import installed_git_commits
stamp = json.loads(pathlib.Path(sys.argv[1]).read_text())
if stamp.get("git_packages") != installed_git_commits(stamp["environment"]):
    raise SystemExit("Installed Git packages differ from setup")
if stamp.get("cuda_tag") != os.environ["CAF_TORCH_CUDA"]:
    raise SystemExit("CUDA build differs from setup")
if stamp.get("packages") != {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}:
    raise SystemExit("Installed packages differ from setup")
for path, head in stamp["git_heads"].items():
    if subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip() != head:
        raise SystemExit("Third-party source differs from setup")
for key in ("pyproject.toml", "scripts/setup_uv.sh", "scripts/egl_preflight.py"):
    if stamp.get(key) != hashlib.sha256(pathlib.Path(key).read_bytes()).hexdigest():
        raise SystemExit("Environment stamp is outdated. Run bash scripts/setup_uv.sh")
PY
done
if [[ "${CHECK_ENV_ONLY}" == "1" ]]; then
    exit 0
fi
exec "$REPO_DIR/.venv_train/bin/python" -Bu -m scripts.run_pipeline "$@"
