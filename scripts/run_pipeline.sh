#!/usr/bin/env bash
set -euo pipefail
export HDF5_USE_FILE_LOCKING="${HDF5_USE_FILE_LOCKING:-FALSE}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false
for _sl_env_f in "$REPO_DIR/.env.swanlab" "$REPO_DIR/../.env.swanlab"; do
    if [[ -f "$_sl_env_f" ]]; then
        while IFS= read -r _sl_ln || [[ -n "$_sl_ln" ]]; do
            _sl_ln="${_sl_ln%$'\r'}"
            _sl_ln="${_sl_ln#"${_sl_ln%%[![:space:]]*}"}"
            [[ -z "$_sl_ln" || "$_sl_ln" == \#* ]] && continue
            if [[ "$_sl_ln" == export[[:space:]]* ]]; then
                _sl_ln="${_sl_ln#export}"
                _sl_ln="${_sl_ln#"${_sl_ln%%[![:space:]]*}"}"
            fi
            [[ "$_sl_ln" != *=* ]] && continue
            _sl_k="${_sl_ln%%=*}"
            _sl_k="${_sl_k%"${_sl_k##*[![:space:]]}"}"
            _sl_v="${_sl_ln#*=}"
            _sl_v="${_sl_v#"${_sl_v%%[![:space:]]*}"}"
            if [[ "${_sl_v:0:1}" == '"' ]]; then
                _sl_v="${_sl_v#\"}"
                _sl_v="${_sl_v%%\"*}"
            elif [[ "${_sl_v:0:1}" == "'" ]]; then
                _sl_v="${_sl_v#\'}"
                _sl_v="${_sl_v%%\'*}"
            else
                _sl_v="${_sl_v%%[[:space:]]#*}"
                _sl_v="${_sl_v%"${_sl_v##*[![:space:]]}"}"
            fi
            if [[ "$_sl_k" =~ ^SWANLAB_[A-Za-z0-9_]+$ && -z "${!_sl_k:-}" ]]; then
                export "$_sl_k=$_sl_v"
            fi
        done < "$_sl_env_f"
    fi
done
_DEFAULT_SWANLAB_MODE="offline"
if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    _DEFAULT_SWANLAB_MODE="online"
fi
export SWANLAB_MODE="${SWANLAB_MODE:-${_DEFAULT_SWANLAB_MODE}}"
export SWANLAB_ASYNC="${SWANLAB_ASYNC:-1}"
export SWANLAB_ON_ONLINE_ERROR="${SWANLAB_ON_ONLINE_ERROR:-offline}"
export CAF_NAS_PREFIXES="${CAF_NAS_PREFIXES:-/mnt/bn/}"
export CAF_REQUIRE_NASTK="${CAF_REQUIRE_NASTK:-0}"
export CAF_STAGE_CKPT="${CAF_STAGE_CKPT:-auto}"
export CAF_COSCHEDULE_CSDW="${CAF_COSCHEDULE_CSDW:-0}"
export CAF_FAST_PER_GPU="${CAF_FAST_PER_GPU:-2}"
export CAF_STAGE_RESUME="${CAF_STAGE_RESUME:-0}"
export CAF_LOCAL_CKPT_DIR="${CAF_LOCAL_CKPT_DIR:-/tmp/caf_vla_ckpt_cache_$(id -u)}"
export CAF_LOCAL_CKPT_MAX_GB="${CAF_LOCAL_CKPT_MAX_GB:-250}"
export STARVLA_ROOT="$REPO_DIR/third_party/starVLA"
export CAF_TORCH_CUDA="${CAF_TORCH_CUDA:-cu129}"
if [[ -z "${CAF_RUA_SERVER_PYTHON:-}" && -x "$REPO_DIR/.venv_rua/bin/python" ]]; then
    export CAF_RUA_SERVER_PYTHON="$REPO_DIR/.venv_rua/bin/python"
fi
required=(train mg rc)
is_train_only=0
CHECK_ENV_ONLY=0
is_eval_deferred=0
is_plan_or_smoke=0
for arg in "$@"; do
    case "$arg" in
        --mg-only) required=(train mg) ;;
        --track-c) required+=(rua) ;;
        --train-only) is_train_only=1 ;;
        --eval-deferred) is_eval_deferred=1 ;;
        --smoke|--plan) is_plan_or_smoke=1 ;;
        --check-env) CHECK_ENV_ONLY=1 ;;
    esac
done
if [[ "$is_train_only" == "1" ]]; then
    required=(train)
    export CAF_SKIP_EGL_ENV=1
    export CAF_SKIP_DISK_CHECK="${CAF_SKIP_DISK_CHECK:-1}"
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
    _egl_backend=""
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
                elif [[ "$_egl_backend" == "nvidia" ]]; then
                    unset EGL_PLATFORM LIBGL_ALWAYS_SOFTWARE
                fi
            fi
        fi
    fi
    if [[ "${_egl_backend}" != "nvidia" && "${is_eval_deferred}" != "1" && "${is_plan_or_smoke}" != "1" && "${CHECK_ENV_ONLY}" != "1" && "${CAF_AUTO_TRAIN_ONLY_ON_NO_EGL:-1}" != "0" ]]; then
        echo "[WARN] No usable NVIDIA hardware EGL runtime detected (backend=${_egl_backend:-none}); switching to --train-only mode." >&2
        is_train_only=1
        required=(train)
        export CAF_SKIP_EGL_ENV=1
        export CAF_SKIP_DISK_CHECK="${CAF_SKIP_DISK_CHECK:-1}"
        unset EGL_PLATFORM LIBGL_ALWAYS_SOFTWARE
        set -- "$@" --train-only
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
_caf_assets_dir="$REPO_DIR/DATA"
_caf_next_dir=0
for _caf_arg in "$@"; do
    if [[ "$_caf_next_dir" == 1 ]]; then
        _caf_assets_dir="$_caf_arg"
        _caf_next_dir=0
        continue
    fi
    case "$_caf_arg" in
        --data-dir) _caf_next_dir=1 ;;
        --data-dir=*) _caf_assets_dir="${_caf_arg#*=}" ;;
    esac
done
if [[ -L "$_caf_assets_dir/CAF-VLA" && ! -e "$_caf_assets_dir/CAF-VLA" ]]; then
    echo "Broken ${_caf_assets_dir}/CAF-VLA symlink. Repair the mount before launch." >&2
    exit 1
fi
for env in "${required[@]}"; do
    dir="$REPO_DIR/.venv_$env"
    [[ -x "$dir/bin/python" ]] || { echo "Run bash scripts/setup_uv.sh for $env" >&2; exit 1; }
    if [[ ( "${CAF_FRESH_INPUTS:-0}" == 1 || ( "${CAF_RESUME_INPUTS:-0}" == 1 && "${CAF_FAST_VERIFY:-1}" == 1 ) ) && "$is_train_only" == 1 && "$CHECK_ENV_ONLY" == 0 && "${STRICT_VENV_STAMP:-0}" != 1 ]]; then
        continue
    fi
    "$dir/bin/python" - "$env" "$dir/.caf_uv_ready.json" <<'PY'
import hashlib, importlib, importlib.metadata, json, os, pathlib, subprocess, sys
env_name, stamp_path = sys.argv[1], pathlib.Path(sys.argv[2])
strict = os.environ.get("STRICT_VENV_STAMP", "0").strip() == "1"
if env_name == "train":
    for mod in ("torch", "torchvision", "transformers", "accelerate", "deepspeed", "diffusers", "h5py", "zstandard"):
        importlib.import_module(mod)
    sv = pathlib.Path(os.environ.get("STARVLA_ROOT", "third_party/starVLA"))
    if not (sv / "starVLA").is_dir():
        raise SystemExit(f"Missing starVLA source under {sv}")
elif env_name in ("mg", "rc"):
    for mod in ("torch", "robosuite", "mujoco"):
        importlib.import_module(mod)
if strict:
    if not stamp_path.is_file():
        raise SystemExit(f"Missing stamp {stamp_path}; run bash scripts/setup_uv.sh")
    from scripts.egl_preflight import installed_git_commits
    stamp = json.loads(stamp_path.read_text())
    if stamp.get("git_packages") != installed_git_commits(stamp["environment"]):
        raise SystemExit("Installed Git packages differ from setup")
    if stamp.get("cuda_tag") != os.environ["CAF_TORCH_CUDA"]:
        raise SystemExit("CUDA build differs from setup")
    if stamp.get("packages") != {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}:
        raise SystemExit("Installed packages differ from setup")
    for path, head in stamp["git_heads"].items():
        if subprocess.check_output(["git", "-c", "safe.directory=*", "-C", path, "rev-parse", "HEAD"], text=True).strip() != head:
            raise SystemExit("Third-party source differs from setup")
    for key in ("pyproject.toml", "scripts/setup_uv.sh", "scripts/egl_preflight.py"):
        if stamp.get(key) != hashlib.sha256(pathlib.Path(key).read_bytes()).hexdigest():
            raise SystemExit("Environment stamp is outdated. Run bash scripts/setup_uv.sh")
elif not stamp_path.is_file():
    print(f"[WARN] Missing stamp {stamp_path}; runtime imports verified, continuing.", file=sys.stderr)
PY
done
if [[ "${CHECK_ENV_ONLY}" == "1" ]]; then
    exit 0
fi
exec "$REPO_DIR/.venv_train/bin/python" -Bu -m scripts.run_pipeline "$@"
