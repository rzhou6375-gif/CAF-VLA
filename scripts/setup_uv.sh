#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-${REPO_DIR}/.uv_python}"
export UV_CACHE_DIR="${REPO_DIR}/.uv_cache"
export REQUIRE_GPU_PREFLIGHT="${REQUIRE_GPU_PREFLIGHT:-0}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH VIRTUAL_ENV
export CAF_TORCH_CUDA="${CAF_TORCH_CUDA:-cu129}"
case "$CAF_TORCH_CUDA" in
    cu124|cu126|cu128|cu129) ;;
    *) echo "Unsupported CAF_TORCH_CUDA" >&2; exit 2 ;;
esac
command -v uv >/dev/null
mkdir -p third_party
SETUP_LOCKDIR="$REPO_DIR/third_party/.setup.lockdir"
SETUP_WAITED=0
while ! mkdir "$SETUP_LOCKDIR" 2>/dev/null; do
    if [[ -d "$SETUP_LOCKDIR" ]]; then
        NOW_S="$(date +%s 2>/dev/null || echo 0)"
        MTIME_S="$(stat -c %Y "$SETUP_LOCKDIR" 2>/dev/null || echo 0)"
        if (( NOW_S > 0 && MTIME_S > 0 && NOW_S - MTIME_S > 1800 )); then
            rm -rf "$SETUP_LOCKDIR" 2>/dev/null || true
            continue
        fi
    fi
    sleep 2
    SETUP_WAITED=$((SETUP_WAITED + 2))
    if (( SETUP_WAITED >= 1800 )); then
        echo "Timed out waiting for setup lock $SETUP_LOCKDIR" >&2
        exit 1
    fi
done
trap 'rm -rf "$SETUP_LOCKDIR" 2>/dev/null || true' EXIT INT TERM

checkout_source() {
    local repo="$1" name="$2" revision="$3" dest="third_party/$2"
    sources+=("$dest")
    if [[ ! -d "$dest" ]]; then
        git clone --filter=blob:none --no-checkout "https://github.com/$repo.git" "$dest"
        git -C "$dest" checkout --detach "$revision"
    fi
    [[ "$(git -C "$dest" rev-parse HEAD)" == "$(git -C "$dest" rev-parse "$revision^{commit}")" ]] ||
        { echo "Unexpected source revision in $dest" >&2; exit 1; }
}

SETUP_ENVS="${SETUP_ENVS:-train,mg,rc}"
for arg in "$@"; do
    case "$arg" in
        --track-c) [[ ",$SETUP_ENVS," == *,rua,* ]] || SETUP_ENVS+=,rua ;;
        *) echo "Unknown setup option $arg" >&2; exit 2 ;;
    esac
done
if [[ ",$SETUP_ENVS," == *,rua,* && "$CAF_TORCH_CUDA" != cu129 ]]; then
    echo "Track C requires the production cu129 environment" >&2
    exit 2
fi
IFS=, read -ra envs <<< "$SETUP_ENVS"
for name in "${envs[@]}"; do
    sources=()
    extras=(--extra "$name")
    version=3.10
    case "$name" in
        train|mg|rc)
            checkout_source starVLA/starVLA starVLA 3422b9f2387b
            extras+=(--extra runtime)
            if [[ "$name" != train ]]; then extras+=(--extra sim); fi
            ;;
        rua)
            version=3.11
            checkout_source roboterax/Fast-RUA Fast-RUA "${RUA_REVISION:-351192a}"
            ;;
        *) echo "Unknown setup environment $name" >&2; exit 2 ;;
    esac
    dir="$REPO_DIR/.venv_$name"
    py="$dir/bin/python"
    if [[ ! -x "$py" ]]; then
        if [[ "${ALLOW_SYSTEM_PYTHON_FALLBACK:-0}" == "1" ]]; then
            uv venv --python "$version" --python-preference managed --link-mode=copy --seed "$dir"
        else
            uv venv --python "$version" --python-preference only-managed --link-mode=copy --seed "$dir"
        fi
    fi
    if [[ "${ALLOW_SYSTEM_PYTHON_FALLBACK:-0}" != "1" ]]; then
        UV_PY_ROOT_REAL="$(readlink -f "$UV_PYTHON_INSTALL_DIR" 2>/dev/null || echo "$UV_PYTHON_INSTALL_DIR")"
        [[ "$(readlink -f "$py")" == "$UV_PY_ROOT_REAL/"* ]] || { echo "Unmanaged Python in $dir" >&2; exit 1; }
    fi
    install_args=(--python "$py" --link-mode=copy)
    project="$REPO_DIR"
    if [[ "$CAF_TORCH_CUDA" != cu129 ]]; then
        project="$dir/.caf_setup"
        mkdir -p "$project"
        edits=(-e "s/cu129/$CAF_TORCH_CUDA/g")
        if [[ "$CAF_TORCH_CUDA" == cu124 ]]; then
            edits+=(-e 's/==2[.]8[.]0+cu124/==2.6.0+cu124/g' -e 's/==0[.]23[.]0+cu124/==0.21.0+cu124/g')
        fi
        sed "${edits[@]}" pyproject.toml > "$project/pyproject.toml"
    fi
    (
        cd "$project"
        uv pip install "${install_args[@]}" -r pyproject.toml "${extras[@]}" --index-strategy unsafe-best-match --extra-index-url "https://download.pytorch.org/whl/${CAF_TORCH_CUDA}"
    )
    if [[ "$name" == mg ]]; then
        checkout_source ARISE-Initiative/robosuite robosuite_mg b9d8d3de5e3dfd1724f4a0e6555246c460407daa
        checkout_source ARISE-Initiative/robomimic robomimic d0b37cf214bd24fb590d182edb6384333f67b661
        checkout_source ARISE-Initiative/robosuite-task-zoo robosuite-task-zoo 74eab7f88214c21ca1ae8617c2b2f8d19718a9ed
        checkout_source NVlabs/mimicgen mimicgen c0fbff22ba40
        uv pip install "${install_args[@]}" --no-deps -e third_party/robosuite_mg -e third_party/robomimic -e third_party/robosuite-task-zoo -e third_party/mimicgen
    elif [[ "$name" == rc ]]; then
        checkout_source ARISE-Initiative/robosuite robosuite_rc v1.5.1
        checkout_source robocasa/robocasa robocasa v0.2
        uv pip install "${install_args[@]}" --no-deps -e third_party/robosuite_rc -e third_party/robocasa
    fi
    "$py" - "$dir" "$version" "$name" "${sources[@]}" <<'PY'
import hashlib
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys

clean_packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}

import torch
import torchvision
import numpy

from scripts.egl_preflight import installed_git_commits, verify_torch_build

directory, version, name, *sources = sys.argv[1:]
assert sys.version.split()[0].startswith(version + ".")
verify_torch_build(torch, torchvision)
if os.environ["REQUIRE_GPU_PREFLIGHT"] == "1":
    assert torch.cuda.is_available()
if name != "rua":
    import accelerate, diffusers, transformers, h5py
if name == "train":
    import csdw.scoring, deepspeed
    from packaging.version import Version
    assert Version(accelerate.__version__) >= Version("1.9.0")
else:
    import mujoco
    assert mujoco.__version__ == {"mg": "2.3.2", "rc": "3.2.6", "rua": "3.3.1"}[name]
if name == "rc":
    import numba
    assert numpy.__version__ == "1.23.3" and numba.__version__ == "0.56.4"
if name == "rua":
    import vllm, sam3
    print("Track C client and SAM3 installed. Set CAF_RUA_SERVER_PYTHON to a server with qwen3_xml support.")
stamp = {"environment": name, "python": version, "cuda": torch.version.cuda}
stamp["cuda_tag"] = os.environ["CAF_TORCH_CUDA"]
stamp["git_packages"] = installed_git_commits(name)
stamp["packages"] = clean_packages
stamp["git_heads"] = {
    path: subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    for path in sources
}
for path in ("pyproject.toml", "scripts/setup_uv.sh", "scripts/egl_preflight.py"):
    stamp[path] = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
target = pathlib.Path(directory) / ".caf_uv_ready.json"
temporary = target.with_suffix(".tmp")
temporary.write_text(json.dumps(stamp, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(target)
PY
done
if [[ "${UV_CACHE_DIR}" == "${REPO_DIR}/.uv_cache" && -d "${UV_CACHE_DIR}" ]]; then
    rm -rf "${UV_CACHE_DIR}"
fi
