from __future__ import annotations

import ast
import collections
import contextlib
import errno
import hashlib
import json
import math
import os
import queue as log_queue
import random
import re
import signal
import socket
import subprocess
import sys
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from email.utils import parsedate_to_datetime
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path
from urllib.parse import quote

from scripts.download_assets import sha256_file
from scripts.shared_guard import shared_guard

ROOT = Path(__file__).resolve().parents[1]
RESULTS = "ZHOURU1/CAF-VLA-runs"
FORBIDDEN_PUBLIC_REPO = "ZHOURU1/CAF-VLA"


def _resolve_results_repo(explicit=""):
    repo = (explicit or os.environ.get("RESULTS_HF_REPO", "") or RESULTS).strip()
    if repo and repo.lower() == FORBIDDEN_PUBLIC_REPO.lower():
        raise PrivacyError(f"Refusing to upload run results to public dataset {repo}")
    return repo


def redact(text):
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MS_TOKEN", "GITHUB_TOKEN", "SWANLAB_API_KEY", "WANDB_API_KEY"):
        value = (os.environ.get(key) or "").strip()
        if value:
            for secret in (quote(value, safe=""), value):
                text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)\b(?:hf_|gh[pousr]_|ms-)[a-z0-9_-]{8,}", "[redacted]", text)
    return re.sub(
        r"(?i)(\bbearer\s+|(?:token|password|api[_-]?key)\s*[:=]\s*)[^\s,;]+", r"\1[redacted]", text
    )


_job_lease = ContextVar("job_lease", default=None)
_aux_job_lease = ContextVar("aux_job_lease", default=None)
_job_stop_event = ContextVar("job_stop_event", default=None)
_resumed_weights = ContextVar("resumed_weights", default=None)


def current_stop_event():
    return _job_stop_event.get()


def current_cancel_file():
    env_p = os.environ.get("CAF_CANCEL_FILE", "").strip()
    return Path(env_p) if env_p else None


def _cancel_is_active_or_unknown(cancel_check):
    if cancel_check is None:
        return False
    try:
        res = cancel_check()
    except OSError:
        return True
    if isinstance(res, str):
        return res != "clear"
    return bool(res)


def _is_transient_control_io(exc):
    return exc.errno in {errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}


def _retry_control_io(operation, *, stop=None):
    for attempt in range(5):
        try:
            return operation()
        except OSError as exc:
            if attempt == 4 or not _is_transient_control_io(exc):
                raise
            delay = 0.2 * (attempt + 1)
            if stop is None:
                time.sleep(delay)
            elif stop.wait(delay):
                raise InterruptedError("Cancelled during NAS I/O retry") from exc


def _atomic_text(path, text, lease=None, *, fence=None):
    _retry_control_io(lambda: path.parent.mkdir(parents=True, exist_ok=True))
    attempt = f"{lease.attempt_id}.{uuid.uuid4().hex[:10]}" if lease else uuid.uuid4().hex
    tmp = path.with_name(f".{attempt}.tmp")
    replaced = False
    try:
        _retry_control_io(lambda: tmp.write_text(text, encoding="utf-8", newline="\n"))
        guarded = fence is not None
        if fence is None:
            fence = lease.fence if lease else contextlib.nullcontext
        for publication in range(2):
            with fence():
                for retry in range(6):
                    try:
                        os.replace(tmp, path)
                        replaced = True
                        return
                    except PermissionError:
                        if os.name != "nt" or retry == 5:
                            raise
                        time.sleep(0.02 * (retry + 1))
                    except OSError as exc:
                        if not _is_transient_control_io(exc):
                            raise
                        try:
                            _retry_control_io(tmp.stat)
                        except FileNotFoundError:
                            if _retry_control_io(path.read_bytes) == text.encode("utf-8"):
                                replaced = True
                                return
                            raise exc
                        if not guarded or publication or _retry_control_io(tmp.read_bytes) != text.encode("utf-8"):
                            raise
                        break
            time.sleep(0.1)
    except BaseException:
        if not replaced:
            with contextlib.suppress(OSError):
                _retry_control_io(lambda: tmp.unlink(missing_ok=True))
        raise


def write_text(path, text):
    _atomic_text(path, redact(text))


def write_json(path, data, *, lease=None, fence=None):
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    _atomic_text(path, text, lease or _job_lease.get(), fence=fence)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def detect_cluster(env=None):
    env = os.environ if env is None else env

    def first(names, default):
        return next((int(env[key]) for key in names.split() if env.get(key, "").strip()), default)

    rank = first("ARNOLD_ID MLP_ROLE_INDEX BYTED_NODE_RANK PET_NODE_RANK NODE_RANK SLURM_NODEID SLURM_PROCID GROUP_RANK OMPI_COMM_WORLD_RANK RANK", 0)
    count = first("ARNOLD_WORKER_NUM MLP_WORKER_NUM BYTED_NUM_NODES PET_NNODES NNODES SLURM_NNODES GROUP_WORLD_SIZE", None)
    if count is None:
        ws = first("WORLD_SIZE", None)
        lws = first("LOCAL_WORLD_SIZE", None)
        if ws is not None and lws is not None and lws > 0 and ws % lws == 0:
            count = ws // lws
    if rank < 0 or (count is not None and rank >= count):
        raise ValueError("Invalid cluster rank")
    return rank, count


def valid_device_id(device):
    return bool(re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*)", device))


def resolve_gpu_indices(raw_ids, *, uuid_map=None):
    ids = [s.strip() for s in raw_ids.split(",")] if isinstance(raw_ids, str) else list(raw_ids)
    if not ids or not all(map(valid_device_id, ids)):
        raise ValueError("Invalid CUDA devices")
    pairs = []
    if any(device.startswith("GPU-") for device in ids):
        mapping = os.environ.get("CAF_GPU_UUID_MAP") if uuid_map is None else uuid_map
        if mapping:
            table = json.loads(mapping)
            if not isinstance(table, dict):
                raise ValueError("CAF_GPU_UUID_MAP must map GPU UUIDs to numeric indices")
            pairs = [(str(index), key) for key, index in table.items()]
        else:
            try:
                devices = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, timeout=30
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise RuntimeError("Cannot resolve CUDA UUIDs to GPU indices with nvidia-smi") from exc
            pairs = [line.split(",", 1) for line in devices.splitlines() if "," in line]
    indices = []
    for device in ids:
        if not device.isdigit():
            matches = [i.strip() for i, key in pairs if key.strip().lower().startswith(device.lower())]
            if len(matches) != 1 or not re.fullmatch("[0-9]+", matches[0]):
                raise ValueError(f"Ambiguous or unknown CUDA UUID {device}")
            device = matches[0]
        indices.append(str(int(device)))
    if len(set(indices)) != len(ids):
        raise ValueError("Duplicate physical CUDA devices")
    return indices


def egl_device_id(device):
    return resolve_gpu_indices([device])[0]


def _egl_library_is_usable(lib_path, search_dirs):
    lib_s = str(lib_path).strip()
    if not lib_s:
        return False
    lp = Path(lib_s)
    if lp.is_absolute():
        if not lp.is_file():
            return False
        if sys.platform.startswith("linux"):
            try:
                import ctypes

                ctypes.CDLL(str(lp))
            except OSError:
                return False
        return True
    for d in search_dirs:
        cand = Path(d) / lib_s
        if cand.is_file():
            if sys.platform.startswith("linux"):
                try:
                    import ctypes

                    ctypes.CDLL(str(cand))
                except OSError:
                    continue
            return True
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL(lib_s)
            return True
        except OSError:
            return False
    return True


def _egl_icd_json_is_usable(json_path, search_dirs):
    if not json_path.is_file():
        return False
    try:
        doc = json.loads(json_path.read_text(encoding="utf-8", errors="ignore"))
    except (OSError, ValueError):
        return False
    icd = doc.get("ICD") if isinstance(doc, dict) else None
    lib_path = str(icd.get("library_path") or "").strip() if isinstance(icd, dict) else ""
    if not lib_path:
        return False
    return _egl_library_is_usable(lib_path, search_dirs)


def _nvidia_egl_caps_allowed(src):
    caps = str(src.get("NVIDIA_DRIVER_CAPABILITIES") or "").strip().lower()
    if not caps:
        return True
    tokens = {t.strip() for t in caps.split(",") if t.strip()}
    return bool(tokens & {"all", "graphics"})


_EGL_RUNTIME_PROBE_CACHE = {}


def _nvidia_egl_runtime_usable(vendor_json, src):
    if not sys.platform.startswith("linux"):
        return True
    if str(src.get("CAF_SKIP_EGL_RUNTIME_PROBE", "0")).strip() == "1":
        return True
    key = (str(vendor_json), str(src.get("CUDA_VISIBLE_DEVICES", "")), str(src.get("NVIDIA_DRIVER_CAPABILITIES", "")))
    if key in _EGL_RUNTIME_PROBE_CACHE:
        return _EGL_RUNTIME_PROBE_CACHE[key]
    probe_env = dict(src)
    probe_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(vendor_json)
    probe_env.pop("LIBGL_ALWAYS_SOFTWARE", None)
    probe_env.pop("EGL_PLATFORM", None)
    probe_code = (
        "import ctypes, sys\n"
        "lib = ctypes.CDLL('libEGL.so.1')\n"
        "lib.eglGetProcAddress.argtypes = [ctypes.c_char_p]\n"
        "lib.eglGetProcAddress.restype = ctypes.c_void_p\n"
        "q_ptr = lib.eglGetProcAddress(b'eglQueryDevicesEXT')\n"
        "d_ptr = lib.eglGetProcAddress(b'eglGetPlatformDisplayEXT')\n"
        "if not q_ptr or not d_ptr:\n"
        "    sys.exit(2)\n"
        "q_fn = ctypes.CFUNCTYPE(ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int))(q_ptr)\n"
        "d_fn = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)(d_ptr)\n"
        "lib.eglInitialize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]\n"
        "lib.eglInitialize.restype = ctypes.c_uint\n"
        "devs = (ctypes.c_void_p * 16)()\n"
        "num = ctypes.c_int(0)\n"
        "if not q_fn(16, devs, ctypes.byref(num)) or num.value <= 0:\n"
        "    sys.exit(3)\n"
        "for i in range(num.value):\n"
        "    dpy = d_fn(0x313F, devs[i], None)\n"
        "    if dpy and lib.eglInitialize(dpy, ctypes.byref(ctypes.c_int(0)), ctypes.byref(ctypes.c_int(0))):\n"
        "        sys.exit(0)\n"
        "sys.exit(4)\n"
    )
    ok = False
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code],
            env=probe_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8.0,
            check=False,
        )
        ok = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _EGL_RUNTIME_PROBE_CACHE[key] = ok
    return ok


def resolve_egl_vendor_info(env=None):
    src = os.environ if env is None else env
    allow_nv = _nvidia_egl_caps_allowed(src)
    search_dirs = [
        "/usr/lib64-nvidia",
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib64",
        "/usr/local/nvidia/lib64",
        "/lib/x86_64-linux-gnu",
        "/usr/lib/x86_64-linux-gnu/nvidia/current",
    ]
    for ld in src.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if ld and ld not in search_dirs:
            search_dirs.append(ld)
    preset = src.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    if preset:
        parts = [p for p in preset.split(os.pathsep) if p]
        if parts and all(_egl_icd_json_is_usable(Path(p), search_dirs) for p in parts):
            is_mesa = all("mesa" in Path(p).name.lower() for p in parts)
            if is_mesa or (allow_nv and _nvidia_egl_runtime_usable(preset, src)):
                return preset, ("mesa" if is_mesa else "nvidia")
    vendor_dirs = (
        "/usr/share/glvnd/egl_vendor.d",
        "/etc/glvnd/egl_vendor.d",
        "/usr/local/share/glvnd/egl_vendor.d",
    )
    if allow_nv:
        for d in vendor_dirs:
            p = Path(d) / "10_nvidia.json"
            if _egl_icd_json_is_usable(p, search_dirs) and _nvidia_egl_runtime_usable(p, src):
                return str(p), "nvidia"
        for d in vendor_dirs:
            dp = Path(d)
            if dp.is_dir():
                for cand in sorted(dp.glob("*nvidia*.json")):
                    if _egl_icd_json_is_usable(cand, search_dirs) and _nvidia_egl_runtime_usable(cand, src):
                        return str(cand), "nvidia"
        for d in search_dirs:
            for ln in ("libEGL_nvidia.so.0", "libEGL_nvidia.so"):
                p = Path(d) / ln
                if _egl_library_is_usable(str(p), search_dirs):
                    synth = Path(tempfile.gettempdir()) / f"caf_10_nvidia_egl_{os.getuid() if hasattr(os, 'getuid') else 0}.json"
                    payload = json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(p)}}) + "\n"
                    if not synth.is_file() or synth.read_text(encoding="utf-8", errors="ignore") != payload:
                        tmp = synth.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_text(payload, encoding="utf-8")
                        os.replace(tmp, synth)
                    if _nvidia_egl_runtime_usable(synth, src):
                        return str(synth), "nvidia"
    for d in vendor_dirs:
        p = Path(d) / "50_mesa.json"
        if _egl_icd_json_is_usable(p, search_dirs):
            return str(p), "mesa"
    for d in vendor_dirs:
        dp = Path(d)
        if dp.is_dir():
            for cand in sorted(dp.glob("*mesa*.json")):
                if _egl_icd_json_is_usable(cand, search_dirs):
                    return str(cand), "mesa"
    for d in search_dirs:
        for ln in ("libEGL_mesa.so.0", "libEGL_mesa.so"):
            p = Path(d) / ln
            if _egl_library_is_usable(str(p), search_dirs):
                synth = Path(tempfile.gettempdir()) / f"caf_50_mesa_egl_{os.getuid() if hasattr(os, 'getuid') else 0}.json"
                payload = json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(p)}}) + "\n"
                if not synth.is_file() or synth.read_text(encoding="utf-8", errors="ignore") != payload:
                    tmp = synth.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(payload, encoding="utf-8")
                    os.replace(tmp, synth)
                return str(synth), "mesa"
    return "", "auto"


def resolve_nvidia_egl_vendor_json(env=None):
    return resolve_egl_vendor_info(env)[0]


def is_mesa_egl_env(env=None):
    src = os.environ if env is None else env
    if src.get("LIBGL_ALWAYS_SOFTWARE") == "1":
        return True
    preset = src.get("__EGL_VENDOR_LIBRARY_FILENAMES", "").strip()
    if preset:
        parts = [p for p in preset.split(os.pathsep) if p]
        if parts and all("mesa" in Path(p).name.lower() for p in parts):
            return True
    return False


def mesa_compat_dir():
    return ROOT / "scripts" / "_mesa_compat"


def _prepend_pythonpath(env, entry):
    entry_s = str(entry)
    cur = env.get("PYTHONPATH", "").strip()
    parts = [p for p in cur.split(os.pathsep) if p]
    if entry_s not in parts:
        env["PYTHONPATH"] = os.pathsep.join([entry_s, *parts]) if parts else entry_s


def install_robosuite_mesa_hook():
    compat_py = mesa_compat_dir() / "sitecustomize.py"
    if not compat_py.is_file():
        return
    import importlib.util

    mod = sys.modules.get("_mesa_compat_sitecustomize")
    if mod is None:
        spec = importlib.util.spec_from_file_location("_mesa_compat_sitecustomize", str(compat_py))
        if spec is None or spec.loader is None:
            return
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_mesa_compat_sitecustomize"] = mod
        spec.loader.exec_module(mod)
    if hasattr(mod, "install"):
        mod.install()


def configure_egl_env(egl_device_id, env=None, *, install_hook=False):
    target = os.environ if env is None else env
    egl_vendor, egl_backend = resolve_egl_vendor_info(target)
    use_mesa = egl_backend == "mesa" or (egl_backend == "auto" and is_mesa_egl_env(target))
    target["MUJOCO_GL"] = "egl"
    target["PYOPENGL_PLATFORM"] = "egl"
    if egl_vendor:
        target["__EGL_VENDOR_LIBRARY_FILENAMES"] = egl_vendor
    else:
        target.pop("__EGL_VENDOR_LIBRARY_FILENAMES", None)
    if use_mesa:
        target["MUJOCO_EGL_DEVICE_ID"] = "0"
        target["EGL_PLATFORM"] = "surfaceless"
        target["LIBGL_ALWAYS_SOFTWARE"] = "1"
        target.setdefault("LP_NUM_THREADS", "4")
        target.pop("EGL_VISIBLE_DEVICE", None)
        target.pop("EGL_VISIBLE_DEVICES", None)
        _prepend_pythonpath(target, mesa_compat_dir())
        if install_hook and target is os.environ:
            install_robosuite_mesa_hook()
    else:
        target["MUJOCO_EGL_DEVICE_ID"] = str(egl_device_id)
        if egl_backend == "nvidia":
            target.pop("EGL_PLATFORM", None)
            target.pop("LIBGL_ALWAYS_SOFTWARE", None)
    return use_mesa


def find_free_port_block(width=3, max_port=65532):
    if not 1 <= width <= 65535 - 1024 or not 1024 <= max_port <= 65536 - width:
        raise ValueError("Invalid port range")
    for _ in range(128):
        start = random.randint(1024, max_port)
        try:
            with contextlib.ExitStack() as stack:
                for port in range(start, start + width):
                    sock = stack.enter_context(socket.socket())
                    sock.bind(("0.0.0.0", port))
                return start
        except OSError:
            continue
    raise RuntimeError("No free port block")


def slot_env(ids, slot, base=None):
    env = dict(os.environ if base is None else base)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if isinstance(ids, str):
        ids = [s.strip() for s in ids.split(",")]
    if env.get("CAF_SKIP_EGL_ENV") == "1" and ids and all(d.startswith("GPU-") for d in ids):
        if not all(map(valid_device_id, ids)) or len(set(map(str.lower, ids))) != len(ids):
            raise ValueError("Invalid or duplicate CUDA UUIDs")
    else:
        ids = resolve_gpu_indices(ids, uuid_map=env.get("CAF_GPU_UUID_MAP"))
    prefix = Path("/tmp") / f"caf_{os.getpid()}_{slot}_{ids[0]}"
    port = find_free_port_block()
    _sl_default = "online" if env.get("SWANLAB_API_KEY", "").strip() else "offline"
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(ids),
        MASTER_PORT=str(port),
        MASTER_ADDR="127.0.0.1",
        TRITON_CACHE_DIR=str(prefix / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(prefix / "inductor"),
        NVIDIA_TF32_OVERRIDE="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        SWANLAB_MODE=env.get("SWANLAB_MODE", _sl_default),
        SWANLAB_ON_ONLINE_ERROR=env.get("SWANLAB_ON_ONLINE_ERROR", "offline"),
    )
    env.pop("SWANLAB_DISABLED", None)
    env.pop("WANDB_DISABLED", None)
    if env.get("CAF_SKIP_EGL_ENV") != "1":
        configure_egl_env(ids[0], env)
    for key in (
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "NODE_RANK",
        "NNODES",
        "NPROC_PER_NODE",
        "NUM_PROCESS",
        "GROUP_RANK",
        "GROUP_WORLD_SIZE",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "SLURM_PROCID",
        "SLURM_NODEID",
        "SLURM_NNODES",
        "SLURM_LOCALID",
        "SLURM_NTASKS",
    ):
        env.pop(key, None)
    for k_env in list(env):
        if k_env.startswith(("PET_", "OMPI_", "PMI_", "PMIX_")):
            env.pop(k_env, None)
    return env


@dataclass(frozen=True)
class Command:
    venv: str
    module: str
    args: tuple[str, ...]
    ranks: int = 1

    def argv(self, env):
        binary = ROOT / f".venv_{self.venv}" / "bin" / "python"
        launcher = []
        if self.ranks > 1:
            launcher = [
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--node-rank=0",
                f"--nproc_per_node={self.ranks}",
            ]
        return [str(binary), *launcher, "-m", self.module, *self.args]


@lru_cache(None)
def cli_schema(module):
    path = ROOT.joinpath(*module.split(".")).with_suffix(".py")
    tree = ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 10))
    options = {}
    literals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            try:
                literals[ast.unparse(node.targets[0])] = ast.literal_eval(node.value)
            except (TypeError, ValueError):
                continue
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or getattr(node.func, "attr", "") != "add_argument":
            continue
        attrs = {}
        for kw in node.keywords:
            try:
                attrs[kw.arg] = ast.literal_eval(kw.value)
            except (TypeError, ValueError):
                value = ast.unparse(kw.value)
                if value.startswith("tuple(") and value[6:-1] in literals:
                    attrs[kw.arg] = tuple(literals[value[6:-1]])
                else:
                    attrs[kw.arg] = literals.get(value, value)
        for arg in node.args:
            if isinstance(arg, ast.Constant) and str(arg.value).startswith("--"):
                options[arg.value] = attrs
                if str(attrs.get("action")).endswith("BooleanOptionalAction"):
                    options["--no-" + arg.value[2:]] = attrs
    return options


def check_cli(command):
    schema = cli_schema(command.module)
    seen = set()
    values = []
    option = None
    for token in (*command.args, "--"):
        if not token.startswith("--"):
            if option is None:
                raise ValueError(f"Unexpected positional argument in {command.module}")
            values.append(token)
            continue
        if option:
            attrs = schema[option]
            flag = attrs.get("action") in (
                "store_true",
                "store_false",
                "store_const",
                "argparse.BooleanOptionalAction",
            )
            n = attrs.get("nargs", 0 if flag else 1)
            if (
                (isinstance(n, int) and len(values) != n)
                or (n == "+" and not values)
                or (n == "?" and len(values) > 1)
            ):
                raise ValueError(f"{command.module} invalid arity for {option}")
            choices = attrs.get("choices")
            cast = {"int": int, "float": float}.get(attrs.get("type"))
            if cast:
                try:
                    for value in values:
                        cast(value)
                except ValueError:
                    raise ValueError(f"{command.module} invalid number for {option}") from None
            if isinstance(choices, (tuple, list)) and any(v not in map(str, choices) for v in values):
                raise ValueError(f"{command.module} invalid choice for {option}")
        if token == "--":
            break
        option, sep, value = token.partition("=")
        if option not in schema:
            raise ValueError(f"{command.module} unknown option {option}")
        seen.add(option)
        values = [value] if sep else []
    for name, attrs in schema.items():
        if attrs.get("required") is True and name not in seen and not any(schema[x] is attrs for x in seen):
            raise ValueError(f"{command.module} missing {name}")
    if command.module == "caf_vla.eval_parallel" and "--policy_kind" in command.args:
        kind = command.args[command.args.index("--policy_kind") + 1]
        if kind in ("caf_vla", "spindle", "a2c2") and "--fast_ckpt" not in seen:
            raise ValueError(f"{kind} missing --fast_ckpt")


def require_space(root, gib):
    if os.environ.get("CAF_SKIP_DISK_CHECK", "0").strip() == "1":
        return
    free = shutil.disk_usage(root).free
    if free < gib * 1024**3:
        raise RuntimeError(
            f"Insufficient disk for next stage. Need {gib} GiB free, found {free / 1024**3:.1f}"
        )


def _read_tail_lines(path, max_lines=200, chunk_size=65536):
    try:
        size = path.stat().st_size
    except OSError:
        return ""
    if size == 0 or max_lines <= 0:
        return ""
    with path.open("rb") as fh:
        pos = size
        chunks = []
        newline_count = 0
        while pos > 0 and newline_count <= max_lines:
            read_len = min(chunk_size, pos)
            pos -= read_len
            fh.seek(pos)
            buf = fh.read(read_len)
            chunks.append(buf)
            newline_count += buf.count(b"\n")
            chunk_size = min(chunk_size * 2, 1024 * 1024)
    data = b"".join(reversed(chunks))
    if pos > 0:
        first_nl = data.find(b"\n")
        if first_nl != -1:
            data = data[first_nl + 1 :]
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return "".join(text.splitlines(keepends=True)[-max_lines:])


class ArtifactMismatch(IOError):
    pass


class PrivacyError(PermissionError):
    pass


def verify_remote(api, path, remote, expected, entry=None, require_lfs=False, results_repo=""):
    repo_id = _resolve_results_repo(results_repo)
    if entry is None:
        entries = api.get_paths_info(repo_id, [remote], repo_type="dataset")
        if len(entries) != 1:
            raise IOError("Remote artifact missing")
        entry = entries[0]
    if entry.size != path.stat().st_size:
        raise ArtifactMismatch("Remote artifact truncated")
    lfs = getattr(entry, "lfs", None)
    if lfs:
        actual = lfs.sha256 if hasattr(lfs, "sha256") else lfs["sha256"]
    elif require_lfs:
        raise ArtifactMismatch("Remote LFS SHA-256 unavailable")
    else:
        with tempfile.TemporaryDirectory(prefix="caf_hf_verify_") as td:
            try:
                downloaded = api.hf_hub_download(
                    repo_id, remote, repo_type="dataset", force_download=True, cache_dir=td
                )
            except TypeError:
                downloaded = api.hf_hub_download(repo_id, remote, repo_type="dataset", force_download=True)
            actual = sha256_file(downloaded)
    if actual != expected:
        raise ArtifactMismatch("Remote SHA-256 mismatch")


def upload_private(api, path, remote, expected, results_repo=""):
    upload_batch(api, [(path, remote, expected)], results_repo=results_repo)


def upload_batch(api, records, lease=None, results_repo=""):
    from huggingface_hub import CommitOperationAdd

    repo_id = _resolve_results_repo(results_repo)
    if not repo_id:
        raise PrivacyError("Missing private RESULTS_HF_REPO for upload")
    if not records or len({remote for _, remote, _ in records}) != len(records):
        raise ValueError("Expected distinct archive paths")
    for retry in range(7):
        try:
            info = api.dataset_info(repo_id)
            if info.private is not True:
                raise PrivacyError("Results dataset must be private")
            if lease:
                lease.check()
                if not info.sha:
                    raise ArtifactMismatch("Missing remote commit identity")
            parent = info.sha if lease else None
            if len(records) == 1:
                path, remote, digest = records[0]
                api.upload_file(
                    path_or_fileobj=str(path), path_in_repo=remote, repo_id=repo_id, repo_type="dataset",
                    parent_commit=parent,
                )
                verify_remote(api, path, remote, digest, results_repo=repo_id)
            else:
                operations = [
                    CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(path))
                    for path, remote, _ in records
                ]
                api.create_commit(
                    repo_id=repo_id,
                    repo_type="dataset",
                    operations=operations,
                    commit_message="Archive completed experiment outputs",
                    parent_commit=parent,
                )
                paths = [remote for _, remote, _ in records]
                entries = {
                    entry.path: entry for entry in api.get_paths_info(repo_id, paths, repo_type="dataset")
                }
                if set(entries) != set(paths):
                    raise IOError("Incomplete remote batch")
                for path, remote, digest in records:
                    verify_remote(api, path, remote, digest, entries[remote], results_repo=repo_id)
            return
        except Exception as exc:
            if isinstance(exc, (PrivacyError, ArtifactMismatch, LeaseLost)):
                raise
            response = getattr(exc, "response", None)
            transient_net = response is None and isinstance(exc, (OSError, TimeoutError, ConnectionError))
            if retry == 6 or (
                not transient_net and getattr(response, "status_code", 0) not in (409, 412, 429, 500, 502, 503, 504)
            ):
                raise
            value = getattr(response, "headers", {}).get("Retry-After", "")
            try:
                delay = float(value)
            except ValueError:
                try:
                    delay = parsedate_to_datetime(value).timestamp() - time.time()
                except (ValueError, TypeError, OverflowError):
                    delay = 0
            time.sleep(max(delay, 2**retry) + random.random())


def failure_archive(directory, published_only=False):
    target = directory / "failed_trajectories.tar.gz"
    files = []
    for folder in sorted(directory.glob("*.failures")):
        report = folder.with_suffix(".json")
        if published_only and not report.is_file():
            continue
        episodes = read_json(report).get("episodes") if report.is_file() else None
        references = None if episodes is None else {
            ep.get(key) for ep in episodes for key in ("failed_trace_file", "failed_keyframe_file")
        }
        for path in sorted(folder.rglob("*")):
            if references is not None and path.name not in references:
                continue
            if path.name.endswith((".png", "_trace.json")) and path.is_file():
                if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("External failure trace")
                files.append(path)
    if not files and not target.is_file():
        return None
    if target.is_file() and all(p.stat().st_mtime_ns <= target.stat().st_mtime_ns for p in files):
        with tarfile.open(target, mode="r:gz") as archive:
            if archive.getnames() == [p.relative_to(directory).as_posix() for p in files]:
                return target
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tarfile.open(tmp, mode="w:gz", compresslevel=3) as archive:
            for path in files:
                archive.add(path, arcname=path.relative_to(directory).as_posix(), recursive=False)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def matches_resume_data(contract, data):
    saved = contract.get("data_dir")
    if saved == str(data):
        return True
    return (
        os.environ.get("CAF_ALLOW_RELOCATED_DATA") == "1"
        and isinstance(saved, str) and Path(saved).is_absolute()
        and data.is_absolute() and data.is_dir()
        and contract.get("local_only") == "True" and contract.get("smoke") == "False"
        and contract.get("rc_mode") == "rc24" and contract.get("rc_action_mode") == "12d"
    )


def _relocated_output(path):
    root = os.environ.get("_CAF_RELOCATED_RUN")
    return bool(root and os.environ.get("CAF_FAST_VERIFY", "1") == "1"
                and os.environ.get("CAF_RESUME_INPUTS") == "1"
                and ".." not in Path(path).parts and Path(path).is_relative_to(root))


def slow_checkpoint_sha(path, record=None):
    path = Path(path)
    if os.environ.get("CAF_FAST_VERIFY", "1") == "1" and path.suffix == ".pt":
        if record is None:
            folder = path.parent.parent if path.parent.name == "checkpoints" else path.parent
            try:
                record = read_json(folder / "TRAINING_COMPLETE.json")
            except (FileNotFoundError, ValueError):
                record = None
        if isinstance(record, dict):
            digest = record.get("final_ckpt_sha256")
            st = path.stat()
            if (record.get("final_ckpt_name") == path.name
                    and record.get("final_ckpt_size") == st.st_size > 0
                    and (record.get("final_ckpt_mtime_ns") == st.st_mtime_ns or _relocated_output(path))
                    and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)):
                return digest
    return sha256_file(path)


def _committed_slow(path, digest=None, *, raise_on_io=False):
    folder = path.parent.parent if path.parent.name == "checkpoints" else path.parent
    try:
        record = read_json(folder / "TRAINING_COMPLETE.json")
        return record.get("final_ckpt_sha256") == (digest or slow_checkpoint_sha(path, record))
    except FileNotFoundError:
        return False
    except OSError:
        if raise_on_io:
            raise
        return False
    except (ValueError, AttributeError):
        return False


def artifacts(directory, *, slow=None):
    if slow is None:
        slow = directory.name == "slow" or directory.parent.parent.name == "slow"
    batches = set()
    for path in sorted(directory.rglob("*")):
        if any(p.startswith((".", "resume_state")) or p in ("server_logs", "wandb", "swanlog")
               for p in path.relative_to(directory).parts):
            continue
        if path.name.endswith(".failures") and path.is_dir():
            batches.add(path.parent)
        elif path.suffix in {".pt", ".json", ".png", ".jsonl"} and path.is_file():
            if path.suffix == ".pt" and slow and not _committed_slow(path):
                continue
            if not any(part.endswith(".failures") for part in path.parts):
                yield path
    for batch in sorted(batches):
        if path := failure_archive(batch):
            yield path


def verify_archived_slow_receipt(
    root,
    pt_path,
    *,
    repo_id="",
    remote_prefix="",
    expected_sha=None,
    check_remote_identity=True,
):
    root = Path(root)
    pt_p = Path(pt_path)
    arch_p = pt_p.with_suffix(".archived.json")
    rel_pt = pt_p.relative_to(root).as_posix()
    if not arch_p.is_file():
        raise ArtifactMismatch(f"Missing archived checkpoint receipt: {rel_pt}")
    arch_rec = read_json(arch_p)
    arch_sha = str(arch_rec.get("sha256") or "")
    if (
        not arch_sha
        or (expected_sha is not None and arch_sha != expected_sha)
        or not _committed_slow(pt_p, arch_sha)
    ):
        raise ArtifactMismatch(f"Archived slow checkpoint identity mismatch: {rel_pt}")
    if check_remote_identity:
        eff_prefix = str(remote_prefix or "").strip("/")
        verified_p = root / "cluster_queue" / "verified" / (rel_pt + ".json")
        if (
            not repo_id
            or not eff_prefix
            or arch_rec.get("repo") != repo_id
            or arch_rec.get("remote") != f"{eff_prefix}/{rel_pt}"
            or not verified_p.is_file()
            or read_json(verified_p) != arch_rec
        ):
            raise ArtifactMismatch(f"Invalid archived checkpoint identity: {rel_pt}")
    return arch_sha, arch_rec


class HuggingFaceResultsSync:
    def __init__(self, root, tag, enabled=True, primary=True, results_repo="", remote_prefix="", warn_only_space=False):
        self.root = root
        self.tag = tag
        self.repo_id = _resolve_results_repo(results_repo) if enabled else ""
        self.remote_prefix = (
            remote_prefix or os.environ.get("CAF_RESULTS_PREFIX", "").strip() or f"runs/{tag}"
        ).strip("/")
        self.enabled = bool(enabled and self.repo_id)
        self.primary = primary
        self.warn_only_space = bool(warn_only_space)
        self.control = root / "cluster_queue"
        self.pending_dir = self.control / "pending"
        self.redacted = self.control / "redacted"
        if enabled and not os.environ.get("HF_TOKEN"):
            raise RuntimeError("Set HF_TOKEN for private results delivery")
        self.lock = threading.RLock()
        self.metadata_lock = threading.Lock()
        self.snapshot_lock = threading.RLock()
        self.delivery = None
        self.refresh = threading.Event()
        self.fatal = None

    @property
    def pending(self):
        if not self.enabled:
            return set()
        result = set()
        with self.metadata_lock:
            for path in self.pending_dir.glob("*.json"):
                with contextlib.suppress(FileNotFoundError):
                    result.add(read_json(path)["relative"])
        return result

    def _upload_lost(self):
        if self.fatal is None:
            self.fatal = RuntimeError("Upload lease lost")

    @contextlib.contextmanager
    def serialized(self):
        with self.lock:
            while True:
                if isinstance(self.fatal, PermissionError):
                    raise self.fatal
                with claim(self.control / "upload.lock", on_lost=self._upload_lost) as acquired:
                    if acquired:
                        yield acquired
                        return
                time.sleep(0.2)

    def send(self, path, timeout=None):
        self.send_many([path], timeout)

    def _stamp(self, rel):
        return self.control / "verified" / (rel + ".json")

    def _pending_path(self, rel):
        return self.pending_dir / (hashlib.sha256(rel.encode()).hexdigest() + ".json")

    def _local(self, rel):
        if Path(rel).is_absolute() or ".." in Path(rel).parts or Path(rel).as_posix() != rel:
            raise ArtifactMismatch("Invalid pending path")
        staged = rel.startswith("logs/") or rel in self.snapshot_names
        path = (self.redacted if staged else self.root) / rel
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ArtifactMismatch("Refusing external result artifact")
        return path

    def _remove_pending(self, path, lease):
        with self.metadata_lock, lease.fence():
            path.unlink(missing_ok=True)

    def _store_pending(self, path, record, lease):
        with self.metadata_lock:
            write_json(path, record, lease=lease)

    def _enqueue(self, path, lease):
        if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Refusing external result artifact")
        base = self.redacted if path.is_relative_to(self.redacted) else self.root
        rel = path.relative_to(base).as_posix()
        if path != self._local(rel):
            raise ValueError("Unredacted or invalid artifact")
        remote = f"{self.remote_prefix}/{rel}"
        dest = self._pending_path(rel)
        stamp = self._stamp(rel)
        stat = path.stat()
        identity = {"repo": self.repo_id, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "remote": remote}
        prior = read_json(stamp) if stamp.is_file() else {}
        digest = sha256_file(path)
        if rel.startswith("slow/") and rel.endswith(".pt") and not _committed_slow(path, digest):
            return
        if prior.get("sha256") == digest and prior.get("remote") == remote and prior.get("repo") == self.repo_id:
            self._remove_pending(dest, lease)
            return
        old = read_json(dest) if dest.exists() else {}
        if old and old.get("sha256") == digest and old.get("remote") == remote and old.get("repo") == self.repo_id:
            return
        if old and old.get("sha256") != digest and rel.endswith(".pt"):
            raise ArtifactMismatch(f"Pending checkpoint changed: {rel}")
        self._store_pending(dest, dict(identity, relative=rel, sha256=digest, attempts=0, next_retry=0), lease)

    def _upload(self, records, timeout, lease):
        payload = []
        for record in records:
            rel = record["relative"]
            path = self._local(rel)
            if (record.get("repo") != self.repo_id or record["remote"] != f"{self.remote_prefix}/{rel}"
                    or not path.is_file() or path.stat().st_size != record["size"]
                    or sha256_file(path) != record["sha256"]):
                raise ArtifactMismatch(f"Pending artifact changed: {rel}")
            payload.append((str(path), record["remote"], record["sha256"]))
        lease.check()
        if isinstance(self.fatal, PermissionError):
            raise self.fatal
        total_bytes = sum(int(r["size"]) for r in records)
        eff_timeout = timeout or max(1800, min(14400, 900 + int(total_bytes / (2 << 20))))
        try:
            subprocess.run(
                [sys.executable, "-m", "scripts.cluster"],
                check=True, capture_output=True, input=json.dumps(payload).encode(),
                env=dict(os.environ, CAF_UPLOAD_LEASE=lease.identity(), RESULTS_HF_REPO=self.repo_id),
                timeout=eff_timeout,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            detail = redact((getattr(exc, "stderr", None) or b"").decode("utf-8", "replace")[-800:])
            if getattr(exc, "returncode", None) == 20:
                self.fatal = PrivacyError(detail)
                raise self.fatal from None
            if getattr(exc, "returncode", None) == 21:
                raise ArtifactMismatch(detail) from None
            for record in records:
                record["attempts"] += 1
                record["next_retry"] = time.time() + min(900, 2 ** min(record["attempts"], 10))
                self._store_pending(self._pending_path(record["relative"]), record, lease)
            print(f"Pending delivery of {len(records)} artifacts. {detail}", file=sys.stderr)
            return False
        for record in records:
            rel = record["relative"]
            path = self._local(rel)
            if sha256_file(path) != record["sha256"]:
                raise ArtifactMismatch(f"Artifact changed during delivery: {rel}")
            receipt = {k: record[k] for k in ("repo", "remote", "sha256", "size", "mtime_ns")}
            write_json(self._stamp(rel), receipt, lease=lease)
            self._remove_pending(self._pending_path(rel), lease)
        return True

    def send_many(self, paths, timeout=None, *, drain=False, defer=False):
        if not self.enabled:
            return
        with self.serialized() as lease:
            selected = set()
            for path in paths:
                rel = path.relative_to(self.redacted if path.is_relative_to(self.redacted) else self.root)
                if not self.primary and rel.parts[0] not in ("results", "slow", "spindle", "init"):
                    continue
                if rel.parts[0] == "logs" and path == self.root / rel:
                    staged = self.redacted / rel
                    if not staged.exists() or staged.stat().st_mtime_ns < path.stat().st_mtime_ns:
                        _atomic_text(staged, redact(path.read_text(encoding="utf-8", errors="replace")), lease)
                    path = staged
                elif rel.as_posix() in self.snapshot_names:
                    staged = self.redacted / rel
                    _atomic_text(staged, path.read_text(encoding="utf-8"), lease)
                    path = staged
                self._enqueue(path, lease)
                selected.add(self._pending_path(rel.as_posix()))
            if defer:
                return
            if drain and self.primary:
                for p in list(self.pending_dir.glob("*.json")):
                    if not p.is_file():
                        continue
                    rec = read_json(p)
                    rel_s = rec.get("relative", "")
                    if (rec.get("repo") != self.repo_id or rec.get("remote") != f"{self.remote_prefix}/{rel_s}") and rel_s:
                        local_p = self._local(rel_s)
                        if local_p.is_file():
                            self._enqueue(local_p, lease)
                    selected.add(p)
            records = [read_json(p) for p in sorted(selected) if p.is_file()]
            records.sort(key=lambda r: (int(r.get("size", 0)), str(r.get("relative", ""))))
            small_recs = [r for r in records if int(r.get("size", 0)) < (512 << 20)]
            large_recs = [r for r in records if int(r.get("size", 0)) >= (512 << 20)]
            batches = [small_recs[i:i + 64] for i in range(0, len(small_recs), 64)]
            batches.extend([r] for r in large_recs)
            for batch in batches:
                if not self._upload(batch, timeout, lease):
                    if not drain:
                        break

    def preflight_verify(self):
        if self.enabled and self.primary:
            path = self.root / "STARTUP_PREFLIGHT.json"
            write_json(path, {"run": self.tag, "started": time.time()})
            self.send(path, timeout=60)

    def archive(self, directory, defer=False):
        if self.enabled:
            self.send_many(artifacts(directory, slow=directory.is_relative_to(self.root / "slow")), defer=defer)

    def _logs(self, final):
        tails = []
        finished = []
        for path in sorted((self.root / "logs").rglob("*.log")):
            if path.is_symlink() or not path.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("External log path")
            rel = path.relative_to(self.root)
            tail = _read_tail_lines(path, max_lines=200)
            tails.append(f"--- {rel.as_posix()} ---\n{tail}\n")
            job = self.control / path.relative_to(self.root / "logs")
            if final or job.with_suffix(".done").is_file() or path.with_suffix(".finished").is_file():
                finished.append(path)
        snapshot = self.root / "logs_tail_snapshot.txt"
        write_text(snapshot, "".join(tails))
        return [snapshot, *finished]

    def _published(self, final):
        for name in (
            "contract.json",
            "assets_provenance.json",
            "track_c_provenance.json",
            "train_only_manifest.json",
            "champion.json",
            "summary.json",
            "base_replay.json",
            "track_status.json",
        ):
            if (self.root / name).is_file():
                yield self.root / name
        if final:
            for folder in ("results", "spindle", "init", "slow"):
                yield from artifacts(self.root / folder, slow=folder == "slow")
            yield from (p for p in (self.root / "features").rglob("*.c1.json") if not p.name.startswith("."))
            for marker in sorted(self.control.glob("*/*.done")):
                if verify_job_outputs(marker):
                    yield marker
            comp_dir = self.control / "completed"
            if comp_dir.is_dir():
                for stamp in sorted(comp_dir.glob("*.json")):
                    if not stamp.name.startswith("."):
                        yield stamp
        if not final:
            batches = set()
            for marker in self.control.glob("*/*.done"):
                if not verify_job_outputs(marker):
                    continue
                try:
                    outputs = read_json(marker).get("outputs", {})
                except FileNotFoundError:
                    continue
                for rel in outputs:
                    path = self.root / rel
                    if (Path(rel).parts[0] in ("results", "spindle", "init", "slow") and path.is_file()
                            and path.suffix in (".pt", ".json", ".jsonl")):
                        yield path
                        if path.with_suffix(".failures").is_dir():
                            batches.add(path.parent)
            for stamp in (self.control / "completed").glob("*.json"):
                for name in read_json(stamp):
                    if name.startswith(("opt:", "producer_slow:")):
                        continue
                    path = (self.root / name.removeprefix("<ROOT>/")) if name.startswith("<ROOT>/") else Path(name)
                    if "wandb" in path.parts or "swanlog" in path.parts:
                        continue
                    if path.is_relative_to(self.root / "features") and path.name.endswith(".c1.json"):
                        if path.is_file():
                            yield path
                    elif path.is_relative_to(self.root / "results") and path.is_file():
                        yield path
                        if path.with_suffix(".failures").is_dir():
                            batches.add(path.parent)
            for batch in batches:
                if path := failure_archive(batch, published_only=True):
                    yield path

    snapshot_names = ("pipeline_state.json", "STATUS.md", "logs_tail_snapshot.txt")

    def snapshot(self, final=False):
        if not self.primary:
            return []
        with self.snapshot_lock:
            counts = collections.Counter(p.parent.name for p in self.control.glob("*/*.done"))
            state = self.root / "pipeline_state.json"
            status = self.root / "STATUS.md"
            with self.metadata_lock:
                pending = sum(1 for _ in self.pending_dir.glob("*.json")) if self.enabled else 0
            write_json(state, dict(time=time.time(), completed=dict(counts), allow_tf32=False, pending=pending))
            rows = [f"# {self.tag}", "", f"Pending transfers {pending}", "", "| Stage | Complete |", "| --- | --- |"]
            rows.extend(f"| {k} | {v} |" for k, v in sorted(counts.items()))
            snapshot, *logs = self._logs(final)
            rows.extend(("", "## Recent logs", ""))
            rows.extend("    " + line for line in snapshot.read_text(encoding="utf-8").splitlines())
            write_text(status, "\n".join(rows) + "\n")
            return [state, status, snapshot, *logs]

    def sweep(self, final=False):
        if not self.primary:
            return
        paths = self.snapshot(final)
        if self.enabled and not isinstance(self.fatal, PermissionError):
            self.send_many(chain(paths, self._published(final)), drain=True)

    def request_sweep(self, queue, prune):
        if not self.enabled:
            try:
                prune()
            except Exception as exc:
                print(f"[SYNC WARN] Local prune skipped after transient error: {exc}", file=sys.stderr, flush=True)
            return

        def deliver():
            try:
                while True:
                    with self.snapshot_lock:
                        if not self.refresh.is_set() or self.fatal:
                            self.delivery = None
                            return
                        self.refresh.clear()
                        paths = self.latest
                    if self.enabled:
                        self.send_many(chain(paths, self._published(False)), drain=True)
                    prune()
            except PermissionError as exc:
                self.fatal = exc
                if queue is not None:
                    queue.cancel()
            except Exception as exc:
                print(f"[SYNC WARN] Background sweep error (training continues): {exc}", file=sys.stderr, flush=True)
                with self.snapshot_lock:
                    self.delivery = None

        with self.snapshot_lock:
            try:
                paths = self.snapshot()
            except OSError as exc:
                print(f"[SYNC WARN] Snapshot skipped after transient NAS error: {exc}", file=sys.stderr, flush=True)
                return
            self.latest = paths
            self.refresh.set()
            if self.delivery is None:
                self.delivery = threading.Thread(target=deliver, daemon=True)
                self.delivery.start()

    def wait_for_sweep(self):
        worker = self.delivery
        if worker:
            worker.join()

    def finish(
        self,
        complete=True,
        *,
        cancel_check=None,
        pre_receipt_hook=None,
        integrity_check=None,
        execution_mode="full",
        lease=None,
        local_metadata_only=False,
    ):
        if not self.primary:
            return
        if execution_mode not in ("full", "train_only", "smoke"):
            raise ValueError(f"Unsupported execution_mode: {execution_mode}")
        receipt = self.root / "DELIVERY_RECEIPT.json"

        def _check_archived_identity(pt_p, expected_sha=None):
            if not self.enabled:
                rel_pt = pt_p.relative_to(self.root).as_posix()
                raise ArtifactMismatch(f"Offline run requires local slow checkpoint: {rel_pt}")
            arch_sha, _ = verify_archived_slow_receipt(
                self.root,
                pt_p,
                repo_id=self.repo_id,
                remote_prefix=self.remote_prefix,
                expected_sha=expected_sha,
                check_remote_identity=True,
            )
            return arch_sha

        local_metadata_only = bool(local_metadata_only and execution_mode == "train_only" and not self.enabled and integrity_check is not None)
        required_slow_shas = {}
        if execution_mode == "smoke":
            checked_stages = ("smoke",)
        elif execution_mode == "train_only":
            checked_stages = (
                "pilot_train",
                "spindle_offline",
                "benchmark_train",
                "kitchen_train",
                "kitchen_post_train",
                "kitchen_cmd_train",
                "kitchen_motion_42_train",
                "kitchen_motion_43_44_train",
                "slow_8",
                "slow_csdw_8",
                "slow_csdw_4",
                "slow_csdw_2",
            )
        else:
            checked_stages = (
                "spindle",
                "spindle_offline",
                "pilot",
                "selection",
                "benchmark",
                "kitchen_cmd_train",
                "kitchen_motion_42_train",
                "kitchen_motion_43_44_train",
                "kitchen",
                "calib_ablation",
                "summary",
                "track",
            )
        receipt_already_marked_incomplete = False
        train_phase = None
        summary_sha = None
        try:
            paths = self.snapshot(final=True)
            self.wait_for_sweep()
            if isinstance(self.fatal, PermissionError):
                raise self.fatal
            complete = complete and self.fatal is None and (not _cancel_is_active_or_unknown(cancel_check))
            if complete and not local_metadata_only:
                slow_root = self.root / "slow"
                if slow_root.is_dir():
                    for p in sorted(slow_root.rglob("*.pt")):
                        if p.is_symlink() or any(part.startswith(".") for part in p.relative_to(slow_root).parts):
                            continue
                        rel_p = p.relative_to(self.root).as_posix()
                        try:
                            cur_sha = sha256_file(p) if self.enabled else slow_checkpoint_sha(p)
                            if not _committed_slow(p, cur_sha):
                                raise ArtifactMismatch(f"Uncommitted or mismatched slow checkpoint: {rel_p}")
                        except FileNotFoundError:
                            cur_sha = _check_archived_identity(p)
                        required_slow_shas[rel_p] = cur_sha
                    for arch_p in sorted(slow_root.rglob("*.archived.json")):
                        if arch_p.is_symlink() or any(part.startswith(".") for part in arch_p.relative_to(slow_root).parts):
                            continue
                        pt_p = arch_p.with_name(arch_p.name.removesuffix(".archived.json") + ".pt")
                        if not self.enabled and pt_p.is_file():
                            continue
                        arch_sha = _check_archived_identity(pt_p)
                        required_slow_shas[pt_p.relative_to(self.root).as_posix()] = arch_sha
                for stage_name in checked_stages:
                    stage_dir = self.control / stage_name
                    if stage_dir.is_dir():
                        for marker in sorted(stage_dir.glob("*.done")):
                            if not verify_job_outputs(marker):
                                raise ArtifactMismatch(f"Completed artifact changed before final delivery: {stage_name}/{marker.name}")
                if integrity_check is not None:
                    integrity_check()
            if self.enabled:
                self.send_many(chain(paths, self._published(True)), drain=True)
            complete = complete and self.fatal is None and (not _cancel_is_active_or_unknown(cancel_check))
            if complete and pre_receipt_hook is not None:
                pre_receipt_hook()
            complete = complete and self.fatal is None and (not _cancel_is_active_or_unknown(cancel_check))
            verified = self.control / "verified"
            files = []
            verified_by_rel = {}
            if self.enabled and verified.is_dir():
                prefix_slash = self.remote_prefix + "/"
                for p in sorted(verified.rglob("*.json")):
                    if p.name == receipt.name + ".json":
                        continue
                    rec = read_json(p)
                    if rec.get("repo") == self.repo_id and str(rec.get("remote", "")).startswith(prefix_slash):
                        rel_v = str(rec.get("remote", "")).removeprefix(prefix_slash)
                        if complete and rel_v.startswith("slow/") and rel_v.endswith(".pt"):
                            local_v = self.root / rel_v
                            try:
                                live_sha = sha256_file(local_v)
                                if live_sha != rec.get("sha256") or not _committed_slow(local_v, live_sha):
                                    raise ArtifactMismatch(f"Slow checkpoint differs from verified archive: {rel_v}")
                            except FileNotFoundError:
                                pass
                        verified_by_rel[rel_v] = rec
                        files.append(rec)
            if complete and not local_metadata_only:
                slow_root = self.root / "slow"
                if slow_root.is_dir():
                    for p in sorted(slow_root.rglob("*.pt")):
                        if p.is_symlink() or any(part.startswith(".") for part in p.relative_to(slow_root).parts):
                            continue
                        rel_s = p.relative_to(self.root).as_posix()
                        try:
                            live_sha = sha256_file(p) if self.enabled else slow_checkpoint_sha(p)
                            if not _committed_slow(p, live_sha):
                                raise ArtifactMismatch(f"Slow checkpoint changed before final receipt: {rel_s}")
                        except FileNotFoundError:
                            live_sha = _check_archived_identity(p)
                        if rel_s in required_slow_shas and required_slow_shas[rel_s] != live_sha:
                            raise ArtifactMismatch(f"Slow checkpoint changed during final delivery: {rel_s}")
                        required_slow_shas[rel_s] = live_sha
                if self.enabled:
                    for rel_s, expected_sha in sorted(required_slow_shas.items()):
                        local_s = self.root / rel_s
                        try:
                            if sha256_file(local_s) != expected_sha or not _committed_slow(local_s, expected_sha):
                                raise ArtifactMismatch(f"Slow checkpoint mismatch before final receipt: {rel_s}")
                        except FileNotFoundError:
                            _check_archived_identity(local_s, expected_sha=expected_sha)
                        rec_v = verified_by_rel.get(rel_s)
                        if rec_v is None or rec_v.get("sha256") != expected_sha:
                            raise ArtifactMismatch(f"Slow checkpoint missing verified delivery record: {rel_s}")
                for stage_name in checked_stages:
                    stage_dir = self.control / stage_name
                    if stage_dir.is_dir():
                        for marker in sorted(stage_dir.glob("*.done")):
                            if not verify_job_outputs(marker):
                                raise ArtifactMismatch(f"Completed artifact changed during final delivery: {stage_name}/{marker.name}")
                            if self.enabled:
                                out_shas = read_json(marker).get("output_sha256") or {}
                                for rel_out, exp_out_sha in out_shas.items():
                                    rec_out = verified_by_rel.get(rel_out)
                                    if rec_out is None or rec_out.get("sha256") != exp_out_sha:
                                        raise ArtifactMismatch(f"Delivered SHA mismatch for {rel_out}")
                if integrity_check is not None:
                    integrity_check()
                complete = complete and self.fatal is None and (not _cancel_is_active_or_unknown(cancel_check))
            if complete and local_metadata_only:
                integrity_check()
                complete = self.fatal is None and not _cancel_is_active_or_unknown(cancel_check)
            pending = sorted(self.pending - {receipt.name})
            delivery_done = bool(complete and not pending)
            train_phase = None
            if execution_mode == "train_only" and (self.root / "train_only_manifest.json").is_file():
                try:
                    train_phase = read_json(self.root / "train_only_manifest.json").get("phase")
                except (OSError, ValueError):
                    train_phase = None
            eval_done = bool(delivery_done and execution_mode == "full")
            slow_train_done = bool(delivery_done and execution_mode in ("full", "train_only"))
            train_done = bool(
                delivery_done
                and (
                    execution_mode == "full"
                    or (execution_mode == "train_only" and train_phase not in ("slow_only", "slow_and_pilot"))
                )
            )
            smoke_done = bool(delivery_done and execution_mode == "smoke")
            summary_p = self.root / "summary.json"
            summary_sha = sha256_file(summary_p) if (eval_done and summary_p.is_file()) else None
            report = dict(
                private_dataset=self.repo_id if self.enabled else None,
                execution_mode=execution_mode,
                train_phase=train_phase,
                smoke_run=(execution_mode == "smoke"),
                verified=files,
                pending=pending,
                finished=time.time(),
                slow_training_complete=slow_train_done,
                training_complete=train_done,
                evaluation_complete=eval_done,
                benchmark_complete=eval_done,
                smoke_complete=smoke_done,
                delivery_complete=delivery_done,
                summary_sha256=summary_sha,
                complete=eval_done,
            )
            with lease.fence() if lease else contextlib.nullcontext():
                if _cancel_is_active_or_unknown(cancel_check):
                    complete = False
                    delivery_done = False
                    eval_done = False
                    slow_train_done = False
                    train_done = False
                    smoke_done = False
                    summary_sha = None
                    report.update(
                        complete=False,
                        slow_training_complete=False,
                        training_complete=False,
                        evaluation_complete=False,
                        benchmark_complete=False,
                        smoke_complete=False,
                        delivery_complete=False,
                        summary_sha256=None,
                    )
                write_json(receipt, report, lease=lease)
            self.send(receipt)
            if _cancel_is_active_or_unknown(cancel_check) and report.get("delivery_complete") is True:
                report.update(
                    complete=False,
                    slow_training_complete=False,
                    training_complete=False,
                    evaluation_complete=False,
                    benchmark_complete=False,
                    smoke_complete=False,
                    delivery_complete=False,
                    pending=sorted(self.pending),
                )
                write_json(receipt, report, lease=lease)
                self.send(receipt)
                complete = False
                if self.enabled and receipt.name in self.pending:
                    receipt_already_marked_incomplete = True
                    raise RuntimeError("Cancelled after publishing completion receipt; failed to deliver updated receipt")
            if self.pending:
                report.update(
                    complete=False,
                    slow_training_complete=False,
                    training_complete=False,
                    evaluation_complete=False,
                    benchmark_complete=False,
                    smoke_complete=False,
                    delivery_complete=False,
                    pending=sorted(self.pending),
                )
                write_json(receipt, report, lease=lease)
                self.send_many([receipt], defer=True)
                receipt_already_marked_incomplete = True
                if complete:
                    raise RuntimeError("Delivery incomplete. See DELIVERY_RECEIPT.json")
            return bool(report.get("delivery_complete"))
        except BaseException as exc:
            if (not receipt_already_marked_incomplete) and receipt.is_file():
                try:
                    pend_safe = sorted(self.pending - {receipt.name})
                except Exception:
                    pend_safe = []
                train_phase_safe = train_phase
                if train_phase_safe is None and execution_mode == "train_only" and (self.root / "train_only_manifest.json").is_file():
                    try:
                        train_phase_safe = read_json(self.root / "train_only_manifest.json").get("phase")
                    except (OSError, ValueError):
                        train_phase_safe = None
                summary_sha_safe = summary_sha
                if summary_sha_safe is None and (self.root / "summary.json").is_file():
                    with contextlib.suppress(OSError):
                        summary_sha_safe = sha256_file(self.root / "summary.json")
                downgraded_on_disk = False
                lease_lost = False
                try:
                    write_json(
                        receipt,
                        dict(
                            private_dataset=self.repo_id if self.enabled else None,
                            execution_mode=execution_mode,
                            train_phase=train_phase_safe,
                            smoke_run=(execution_mode == "smoke"),
                            verified=[],
                            pending=pend_safe,
                            finished=time.time(),
                            slow_training_complete=False,
                            training_complete=False,
                            evaluation_complete=False,
                            benchmark_complete=False,
                            smoke_complete=False,
                            delivery_complete=False,
                            summary_sha256=summary_sha_safe,
                            complete=False,
                        ),
                        lease=lease,
                    )
                    downgraded_on_disk = True
                except LeaseLost:
                    lease_lost = True
                except OSError:
                    with contextlib.suppress(OSError, LeaseLost):
                        if lease is not None:
                            with lease.fence():
                                receipt.unlink(missing_ok=True)
                        else:
                            receipt.unlink(missing_ok=True)
                if not lease_lost:
                    with self.metadata_lock, contextlib.suppress(OSError):
                        self._pending_path(receipt.name).unlink(missing_ok=True)
                if (
                    downgraded_on_disk
                    and self.enabled
                    and not isinstance(self.fatal, PermissionError)
                    and not isinstance(exc, (KeyboardInterrupt, SystemExit))
                ):
                    try:
                        self.send(receipt)
                    except Exception:
                        with self.metadata_lock, contextlib.suppress(OSError):
                            self._pending_path(receipt.name).unlink(missing_ok=True)
            raise


def prune_slow(path, root, requested, api=None, *, commit_guard=None, tag=None, remote_prefix="", results_repo=""):
    if not requested:
        return
    repo_id = _resolve_results_repo(results_repo)
    rel = path.relative_to(root)
    if (
        path.is_symlink()
        or not path.resolve().is_relative_to((root / "slow").resolve())
        or path.suffix != ".pt"
    ):
        raise ValueError("Unsafe slow model removal")
    stamp = root / "cluster_queue" / "verified" / (rel.as_posix() + ".json")
    record = read_json(stamp)
    eff_prefix = (remote_prefix or f"runs/{tag or root.name}").strip("/")
    if (
        record["sha256"] != sha256_file(path)
        or record["remote"] != f"{eff_prefix}/{rel.as_posix()}"
        or record.get("repo") != repo_id
    ):
        raise ArtifactMismatch("Local model differs from verified archive")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
    if api.dataset_info(repo_id).private is not True:
        raise PrivacyError("Refusing to prune against a public dataset")
    verify_remote(api, path, record["remote"], record["sha256"], require_lfs=True, results_repo=repo_id)
    if sha256_file(path) != record["sha256"]:
        raise ArtifactMismatch("Model changed during remote verification")
    with commit_guard() if commit_guard else contextlib.nullcontext(True) as allowed:
        if allowed:
            write_json(path.with_suffix(".archived.json"), record)
            path.unlink()


_CHECKPOINT_INPUT_FLAGS = frozenset({
    "--slow_ckpt", "--fast_ckpt", "--ckpt_path", "--reference_fast", "--rua_ckpt", "--sam3_ckpt",
})


def _command_options(args):
    flag = None
    for token in args:
        if token == "--":
            break
        if token.startswith("--"):
            flag, _, value = token.partition("=")
            yield flag, value
        elif flag:
            yield flag, token


def _checkpoint_staging_enabled(env):
    require_nastk = env.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    stage_mode = env.get("CAF_STAGE_CKPT", "auto" if require_nastk else "0").strip().lower()
    return stage_mode not in ("0", "off", "false", "no")


def _prepare_command_checkpoints(command, env, cancelled, stack):
    if not _checkpoint_staging_enabled(env):
        return env
    require_nastk = env.get("CAF_REQUIRE_NASTK", "0").strip() == "1"
    options = tuple(_command_options(command.args))
    if command.module.endswith(".spindle") and ("--offline_pack_only", "") in options:
        return env
    if command.module == "caf_vla.cache_builder" and any(
        flag == "--mode" and value in ("make_2fold_splits", "stitch_2fold") for flag, value in options
    ):
        return env

    from caf_vla import ckpt_io

    temporary = env.get("CAF_LOCAL_FAST_TRAIN") == "1" and command.module in (
        "caf_vla.cache_builder", "caf_vla.train_stage2_fast", "caf_vla.a2c2_adapter",
        "scripts.diag_parity", "scripts.fit_qfixed",
    )
    stack.enter_context(ckpt_io.temporary_checkpoint_inputs() if temporary else ckpt_io.launch_checkpoint_pin())
    fallback = []
    if env.get("CAF_DEFER_VLM") == "1" and command.module in (
        "caf_vla.train_stage1_slow", "caf_vla.cache_builder", "scripts.diag_parity", "scripts.init_action_head",
    ):
        source = env["CAF_BASE_VLM"]
        local = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=not require_nastk, stop=cancelled)
        env = dict(env, CAF_BASE_VLM=str(local))
        if env.get("CAF_VERIFIED_BACKBONE"):
            env["CAF_VERIFIED_BACKBONE"] = str(local)
        if ckpt_io.is_nas_path(local):
            fallback.append(str(local))
    if (command.module == "caf_vla.train_stage1_slow" and env.get("CAF_RELOAD_VLACT")
            and not env.get("CAF_VERIFIED_BACKBONE") and env.get("CAF_SOURCE_VLACT")):
        source = env["CAF_SOURCE_VLACT"]
        key = env["CAF_RELOAD_VLACT"]
        local = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=not require_nastk,
                                           stop=cancelled, expected_file_key=key)
        if ckpt_io.wave_input_key(source, local) != key:
            raise RuntimeError("VLAct source changed between Slow and CSDW")
        if ckpt_io.is_nas_path(local):
            fallback.append(str(local))
        env = dict(env, CAF_VLACT_CKPT=str(local))
    if temporary and command.module == "caf_vla.a2c2_adapter" and env.get("CAF_RESNET18_CKPT"):
        options += (("--ckpt_path", env["CAF_RESNET18_CKPT"]),)
    prepared = {}
    seen = set()
    for flag, value in options:
        if cancelled.is_set():
            raise InterruptedError(command.module)
        if flag not in _CHECKPOINT_INPUT_FLAGS or not value:
            continue
        try:
            source = (ROOT / Path(value).expanduser()).resolve()
            if source in seen or not ckpt_io.is_nas_path(source) or not source.is_file():
                continue
        except (OSError, RuntimeError):
            if require_nastk:
                raise
            continue
        seen.add(source)
        local = ckpt_io.stage_ckpt_for_load(source, allow_direct_fallback=not require_nastk, stop=cancelled)
        if ckpt_io.is_nas_path(local):
            fallback.append(str(source))
            continue
        prepared[str(source)] = str(local)
        with contextlib.suppress(OSError, ValueError):
            print(f"[CKPT_STAGE] prelaunch {flag} {source} -> {local}", flush=True)
    if prepared:
        env = dict(env, CAF_PREPARED_INPUTS=json.dumps(prepared))
    if fallback or (prepared and "CAF_DIRECT_INPUTS" in env):
        try:
            inherited = json.loads(env.get("CAF_DIRECT_INPUTS", "[]"))
        except (TypeError, ValueError):
            inherited = []
        if not isinstance(inherited, list):
            inherited = []
        direct = list(dict.fromkeys(
            value for value in [*inherited, *fallback] if isinstance(value, str) and value not in prepared
        ))
        env = dict(env)
        env.pop("CAF_DIRECT_INPUTS", None)
        if direct:
            env["CAF_DIRECT_INPUTS"] = json.dumps(direct)
    return env


def run_streaming(command, env, log, cancelled):
    if cancelled.is_set():
        raise InterruptedError(command.module)
    if env.get("CAF_LOCAL_FAST_TRAIN") != "1":
        check_cli(command)
    if command.module != "scripts.download_assets":
        env = {
            k: v
            for k, v in env.items()
            if k not in ("HF_TOKEN", "MS_TOKEN", "GITHUB_TOKEN", "HUGGING_FACE_HUB_TOKEN")
        }
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
        _sl_default = "online" if env.get("SWANLAB_API_KEY", "").strip() else "offline"
        env["SWANLAB_MODE"] = env.get("SWANLAB_MODE", _sl_default)
        env.setdefault("SWANLAB_ON_ONLINE_ERROR", "offline")
        env.pop("SWANLAB_DISABLED", None)
        env.pop("WANDB_DISABLED", None)
    elif "--offline" in command.args:
        env = dict(env)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    env = dict(env, PATH=str(ROOT / f".venv_{command.venv}" / "bin") + os.pathsep + env.get("PATH", ""))
    env.pop("CAF_PREPARED_INPUTS", None)

    slow = command.module == "caf_vla.train_stage1_slow"
    interrupt = current_stop_event()
    with contextlib.ExitStack() as staging:
        before = time.monotonic()
        env = _prepare_command_checkpoints(command, env, cancelled, staging)
        if env.get("CAF_LOCAL_FAST_TRAIN") == "1":
            with contextlib.suppress(OSError, ValueError):
                print(f"[PERF] phase=inputs_ready task={Path(log).stem} module={command.module} "
                      f"elapsed_s={time.monotonic() - before:.2f}", flush=True)
        argv = command.argv(env)
        if slow:
            with contextlib.suppress(OSError, ValueError):
                print(f"[PERF] phase=slow_spawn task={log.stem} ranks={command.ranks}", flush=True)
        if cancelled.is_set():
            raise InterruptedError(command.module)
        proc = subprocess.Popen(
            argv,
            env=env,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            rc = _stream_child_output(proc, log, slow, interrupt)
        except BaseException:
            proc.wait()
            raise
    if rc:
        raise RuntimeError(f"{command.module} exited with code {rc}. See {log}")


def _stream_child_output(proc, log, slow, interrupt):
    lines = log_queue.Queue(maxsize=512)
    reader_done = threading.Event()
    dropped = 0

    def read_output():
        nonlocal dropped
        try:
            for line in proc.stdout:
                try:
                    lines.put_nowait(line)
                except log_queue.Full:
                    dropped += 1
        except Exception as exc:
            with contextlib.suppress(log_queue.Full):
                lines.put_nowait(f"[LOG WARN] Output stream failed: {type(exc).__name__}\n")
            with contextlib.suppress(OSError, ValueError, TypeError, AttributeError):
                fd = proc.stdout.fileno()
                while os.read(fd, 65536):
                    pass
        finally:
            reader_done.set()
            with contextlib.suppress(log_queue.Full):
                lines.put_nowait(None)
            with contextlib.suppress(OSError, ValueError, AttributeError):
                proc.stdout.close()

    def open_log():
        log.parent.mkdir(parents=True, exist_ok=True)
        return log.open("a", encoding="utf-8", newline="\n")

    def write_log():
        out = None
        try:
            out = _retry_control_io(open_log)
            warned = False
            while True:
                line = lines.get()
                if line is None:
                    break
                txt = redact(line)
                if txt.startswith("[PERF] phase="):
                    with contextlib.suppress(OSError, ValueError):
                        print(f"[{log.stem}] {txt.rstrip()}", flush=True)
                try:
                    out.write(txt)
                    out.flush()
                    warned = False
                except (OSError, ValueError) as exc:
                    if not warned:
                        with contextlib.suppress(OSError, ValueError):
                            print(f"[LOG WARN] {log.name}: {exc}", file=sys.stderr, flush=True)
                    warned = True
                if reader_done.is_set() and lines.empty():
                    break
            if dropped:
                out.write(f"[LOG WARN] Dropped {dropped} lines while log output was backlogged.\n")
        except (OSError, ValueError) as exc:
            with contextlib.suppress(OSError, ValueError):
                print(f"[LOG WARN] {log.name}: {exc}", file=sys.stderr, flush=True)
        finally:
            if out is not None:
                with contextlib.suppress(OSError, ValueError):
                    out.close()

    writer = threading.Thread(target=write_log, daemon=True)
    threading.Thread(target=read_output, daemon=True).start()
    writer.start()
    while proc.poll() is None:
        if interrupt is not None and interrupt.is_set():
            with contextlib.suppress(OSError, AttributeError):
                if os.name == "nt":
                    proc.terminate()
                else:
                    os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError, AttributeError):
                    if os.name == "nt":
                        proc.kill()
                    else:
                        os.killpg(proc.pid, signal.SIGKILL)
            break
        try:
            proc.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            continue
        break
    rc = proc.wait()
    writer.join(timeout=5.0)
    return rc


_LEASE_GUARD_LOCKS_META = threading.Lock()
_LEASE_GUARD_LOCKS = {}
_LEASE_GUARD_LOCAL = threading.local()


def _guard_key(path):
    key = os.path.normcase(str(path.parent.resolve()))
    if os.name == "nt":
        if key.startswith("\\\\?\\unc\\"):
            return "\\\\" + key[8:]
        key = key.removeprefix("\\\\?\\")
    return key


@contextlib.contextmanager
def _lease_guard(path):
    guard_dir = path.parent / ".lease_guards"
    guard_dir.mkdir(parents=True, exist_ok=True)
    guard_path = guard_dir / "dir.guard"
    key = _guard_key(path)
    held = getattr(_LEASE_GUARD_LOCAL, "held", None)
    if held is None:
        held = set()
        _LEASE_GUARD_LOCAL.held = held
    if key in held:
        yield
        return
    with _LEASE_GUARD_LOCKS_META:
        tlock = _LEASE_GUARD_LOCKS.get(key)
        if tlock is None:
            tlock = threading.Lock()
            _LEASE_GUARD_LOCKS[key] = tlock
    backend = guard_path.open("a+b") if os.name == "nt" else shared_guard(guard_path)
    with tlock, backend as guard:
        if os.name == "nt":
            import msvcrt

            guard.seek(0)
            msvcrt.locking(guard.fileno(), msvcrt.LK_LOCK, 1)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            if os.name == "nt":
                guard.seek(0)
                with contextlib.suppress(OSError):
                    msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)


def _owns_inode(path, expected_ino, token):
    try:
        return path.stat().st_ino == expected_ino and path.read_text(encoding="ascii") == token
    except (FileNotFoundError, UnicodeError):
        return False


class LeaseLost(RuntimeError):
    pass


class LeaseUnavailable(LeaseLost):
    pass


@dataclass
class Lease:
    path: Path
    inode: int
    attempt_id: str
    lost: threading.Event

    def identity(self):
        return json.dumps([str(self.path), self.inode, self.attempt_id])

    @classmethod
    def from_identity(cls, identity):
        path, inode, token = json.loads(identity)
        return cls(Path(path), inode, token, threading.Event())

    def check(self):
        if self.lost.is_set() or not _owns_inode(self.path, self.inode, self.attempt_id):
            raise LeaseLost(f"Lease lost for {self.path.name}")

    @contextlib.contextmanager
    def fence(self):
        with _lease_guard(self.path):
            _retry_control_io(self.check)
            yield


def _remove_lease(path, original, stale_after, token=None):
    with _lease_guard(path):
        try:
            current = path.stat()
            if not os.path.samestat(original, current) or original.st_mtime_ns != current.st_mtime_ns:
                return False
            if token is not None:
                if not _owns_inode(path, original.st_ino, token):
                    return False
                path.unlink()
                return True
            if time.time() - current.st_mtime <= stale_after:
                return False
            owner = path.read_text(encoding="ascii")
            guard = path.with_name(f".{path.name}.{original.st_ino}.{original.st_mtime_ns}.reap")
            if guard.exists():
                if time.time() - guard.stat().st_mtime <= stale_after:
                    return False
                guard.unlink()
            guard.touch(exist_ok=False)
            try:
                guard_created = guard.stat().st_mtime
                current = path.stat()
                if (not os.path.samestat(original, current)
                        or original.st_mtime_ns != current.st_mtime_ns
                        or time.time() - current.st_mtime <= stale_after
                        or not _owns_inode(path, original.st_ino, owner)
                        or time.time() - guard_created > stale_after / 4):
                    return False
                path.unlink()
                return True
            finally:
                guard.unlink(missing_ok=True)
        except (FileNotFoundError, FileExistsError):
            return False


def _create_lease(path, stale_after, token):
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    for attempt in range(8):
        with _lease_guard(path):
            try:
                fd = os.open(path, flags, 0o600)
            except FileExistsError:
                try:
                    original = path.stat()
                except FileNotFoundError:
                    continue
            except OSError as exc:
                if not _is_transient_control_io(exc):
                    raise
                try:
                    owner = _retry_control_io(lambda: path.read_text(encoding="ascii"))
                except FileNotFoundError:
                    raise exc from None
                except (OSError, UnicodeError) as check_err:
                    raise RuntimeError(f"Cannot verify failed lease creation for {path.name}") from check_err
                if owner and owner != token:
                    return None
                raise RuntimeError(f"Uncertain lease creation for {path.name}") from exc
            else:
                write_err = None
                try:
                    with os.fdopen(fd, "wb", buffering=0) as stream:
                        payload = token.encode("ascii")
                        try:
                            if stream.write(payload) != len(payload):
                                raise OSError(errno.EIO, "Short lease token write")
                        except OSError as exc:
                            if not _is_transient_control_io(exc):
                                raise
                            write_err = exc
                            stream.seek(0)
                            if stream.write(payload) != len(payload):
                                raise OSError(errno.EIO, "Short lease token rewrite")
                except OSError as exc:
                    if not _is_transient_control_io(exc):
                        raise
                    write_err = exc
                try:
                    ino = _retry_control_io(path.stat).st_ino
                    if write_err is not None and not _retry_control_io(lambda: _owns_inode(path, ino, token)):
                        raise RuntimeError(f"Cannot verify the lease token for {path.name}") from write_err
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    raise RuntimeError(f"Cannot verify created lease for {path.name}") from exc
                return Lease(path, ino, token, threading.Event())
        if attempt >= 4 or time.time() - original.st_mtime <= stale_after or not _remove_lease(path, original, stale_after):
            break
    return None


@contextlib.contextmanager
def _try_claim_soft(path, **kw):
    cm = claim(path, **kw)
    try:
        acquired = cm.__enter__()
    except OSError as exc:
        if not _is_transient_control_io(exc):
            raise
        yield (None, exc)
        return
    exc_info = (None, None, None)
    try:
        yield (acquired, None)
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        cm.__exit__(*exc_info)


@contextlib.contextmanager
def claim(path, stale_after=600, interval=30, on_lost=None, token=None, *, acquire_stop=None):
    attempt_id = token or uuid.uuid4().hex

    def acquire():
        if acquire_stop is not None and acquire_stop.is_set():
            raise InterruptedError(f"Cancelled before acquiring {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        return _create_lease(path, stale_after, attempt_id)

    lease = acquire() if acquire_stop is None else _retry_control_io(acquire, stop=acquire_stop)
    if lease is None:
        yield False
        return
    stop = threading.Event()

    def renew():
        while not stop.wait(interval):
            try:
                with lease.fence():
                    os.utime(path, None)
            except LeaseLost:
                if stop.wait(2.0):
                    return
                try:
                    if _owns_inode(path, lease.inode, lease.attempt_id):
                        continue
                except OSError:
                    continue
                lease.lost.set()
                if on_lost:
                    on_lost()
                return
            except (OSError, RuntimeError) as exc:
                with contextlib.suppress(OSError, ValueError):
                    print(f"[LEASE WARN] {path.name}: {exc}", file=sys.stderr, flush=True)

    thread = threading.Thread(target=renew, daemon=True) if interval is not None else None
    if thread is not None:
        thread.start()

    def release():
        with contextlib.suppress(FileNotFoundError):
            original = path.stat()
            if original.st_ino == lease.inode:
                _remove_lease(path, original, stale_after, lease.attempt_id)

    try:
        yield lease
        _retry_control_io(lease.check)
    finally:
        if thread is not None:
            stop.set()
            thread.join()
        _retry_control_io(release)


def output_sizes(root, paths):
    sizes = {}
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe job output {path}")
        size = path.stat().st_size
        if not size:
            raise ValueError(f"Empty job output {path}")
        sizes[path.relative_to(root).as_posix()] = size
    return sizes


def _result_digest(path):
    if path.suffix != ".pt":
        return sha256_file(path)
    from caf_vla.ckpt_io import _stat_sig, saved_result_sha

    previous = _resumed_weights.get()
    signature = _stat_sig(path)
    if previous and path in previous and previous[path][0] == signature:
        return previous[path][1]
    digest = saved_result_sha(path, signature) or sha256_file(path)
    if previous is not None:
        previous[path] = (signature, digest)
    return digest


def output_shas(root, paths):
    shas = {}
    for path in paths:
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Missing or unsafe job output {path}")
        rel = path.relative_to(root).as_posix()
        if rel.endswith((".json", ".jsonl", ".pt")):
            shas[rel] = slow_checkpoint_sha(path) if rel.startswith("slow/") else _result_digest(path)
    return shas


def verify_job_outputs(done, expected_contract=None, inputs_sha=None, *, raise_on_io=False,
                       sizes_only=False, expected_paths=None, reuse_fast=False):
    root = done.parents[2]
    try:
        record = read_json(done)
        if not isinstance(record, dict):
            return False
        if expected_contract is not None and record.get("contract_sha") != expected_contract:
            return False
        if inputs_sha is not None and record.get("inputs_sha") != inputs_sha:
            return False
        sizes = record["outputs"]
        if not sizes or output_sizes(root, (root / rel for rel in sizes)) != sizes:
            return False
        if sizes_only:
            return expected_paths is None or set(sizes) == {p.relative_to(root).as_posix() for p in expected_paths}
        hashed_rels = [rel for rel in sizes if rel.endswith((".json", ".jsonl", ".pt"))]
        if hashed_rels:
            shas = record.get("output_sha256")
            if not isinstance(shas, dict):
                return False
            published = done.stat().st_mtime_ns if reuse_fast else None
            for rel in hashed_rels:
                expected_sha = shas.get(rel)
                if not isinstance(expected_sha, str):
                    return False
                if (published is not None and rel.startswith("results/") and rel.endswith(".pt")
                        and re.fullmatch("[a-f0-9]{64}", expected_sha)
                        and (_relocated_output(root) or max((st := (root / rel).stat()).st_mtime_ns, st.st_ctime_ns) <= published)):
                    continue
                actual_sha = slow_checkpoint_sha(root / rel) if rel.startswith("slow/") else _result_digest(root / rel)
                if actual_sha != expected_sha:
                    return False
                if rel.startswith("slow/") and rel.endswith(".pt"):
                    if not _committed_slow(root / rel, actual_sha, raise_on_io=raise_on_io):
                        return False
        return True
    except FileNotFoundError:
        return False
    except OSError:
        if raise_on_io:
            raise
        return False
    except (KeyError, TypeError, ValueError):
        return False


@contextlib.contextmanager
def job_fence():
    leases = []
    seen = set()
    stop = current_stop_event()
    primary = _job_lease.get()
    if primary is None and (identity := os.environ.get("CAF_JOB_LEASE")):
        primary = Lease.from_identity(identity)
    aux = _aux_job_lease.get()
    if aux is None and (aux_identity := os.environ.get("CAF_SLOW_LEASE")):
        aux = Lease.from_identity(aux_identity)
    for item in (primary, aux):
        if item is not None:
            path = _retry_control_io(item.path.resolve, stop=stop)
            key = (str(path), item.inode, item.attempt_id)
            if key not in seen:
                seen.add(key)
                leases.append(item)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_publication_fence(leases, current_cancel_file(), stop))
        except OSError as exc:
            if not leases or not _is_transient_control_io(exc):
                raise
            raise LeaseUnavailable(str(exc)) from exc
        yield


@contextlib.contextmanager
def _publication_fence(leases, cancel_path, stop):
    leases = [lease for lease in leases if lease is not None]
    paths = [lease.path for lease in leases]
    if cancel_path is not None:
        paths.append(cancel_path)
    guard_paths = _retry_control_io(
        lambda: {_guard_key(p): p for p in paths},
        stop=stop,
    )
    with contextlib.ExitStack() as stack:
        for gkey in sorted(guard_paths):
            _retry_control_io(lambda: stack.enter_context(_lease_guard(guard_paths[gkey])), stop=stop)
        for lease in leases:
            _retry_control_io(lease.check, stop=stop)
        if cancel_path is not None:
            try:
                _retry_control_io(cancel_path.stat, stop=stop)
            except FileNotFoundError:
                pass
            else:
                raise InterruptedError(f"Cancelled before publication: {cancel_path.name}")
        if stop is not None and stop.is_set():
            raise InterruptedError("Cancelled before publication")
        yield


_feature_budget_lock = threading.Lock()
_feature_reservations = {}


def _release_feature_space(ticket):
    with _feature_budget_lock:
        _feature_reservations.pop(ticket)


def _feature_scratch(cmd, target, env):
    if (env.get("CAF_LOCAL_FAST_TRAIN") != "1" or cmd.module != "caf_vla.cache_builder"
            or target.name not in ("anchor.h5", "wrist.npy") or "--out_c1_json" in cmd.args
            or "--pack_dir" not in cmd.args or "--smoke" in cmd.args
            or not hasattr(os, "O_DIRECTORY")):
        return None
    from caf_vla.ckpt_io import _local_cache_root, is_nas_path
    from caf_vla.local_features import _available_bytes, _feature_limit, _local_disk, _reserved_wrist_bytes

    try:
        if not is_nas_path(target.parent):
            return None
        pack = ROOT / cmd.args[cmd.args.index("--pack_dir") + 1]
        rows = sum(read_json(pack / "manifest.json")["fit_episode_lengths"])
        estimate = rows * (524288 if target.suffix == ".npy" else 65536) + (8 << 20)
        if rows <= 0 or estimate > _feature_limit(target):
            return None
        root = _local_cache_root()
        root.mkdir(parents=True, exist_ok=True)
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            if not _local_disk(fd):
                return None
            if (target.parts[-3:] == ("rc24", "motion_42", "wrist.npy")
                    and _reserved_wrist_bytes(target, cmd_only=True)):
                return None
            with contextlib.ExitStack() as resources:
                ticket = object()
                with _feature_budget_lock:
                    if _available_bytes(fd) < (80 << 30) + estimate + sum(_feature_reservations.values()):
                        return None
                    _feature_reservations[ticket] = estimate
                resources.callback(_release_feature_space, ticket)
                directory = resources.enter_context(tempfile.TemporaryDirectory(
                    dir=root, prefix="feature-", ignore_cleanup_errors=True))
                return Path(directory), resources.pop_all()
        finally:
            os.close(fd)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError):
        return None


def _upload_feature(local, temp, stop):
    from caf_vla import ckpt_io

    temp.parent.mkdir(parents=True, exist_ok=True)
    sig = ckpt_io._stat_sig(local)
    tool = ckpt_io.resolve_nastk_bin()
    if tool:
        try:
            ckpt_io._copy_one_file(local, temp, sig, tool, stop=stop)
            return
        except ckpt_io._NastkTransferError:
            pass
    with local.open("rb") as src, temp.open("xb") as dst:
        while block := src.read(16 << 20):
            if stop.is_set():
                raise InterruptedError(temp.name)
            dst.write(block)
    if temp.stat().st_size != sig[2]:
        raise OSError("Short feature upload")


def _run_attempt(cmd, env, log, stop, lease):
    dispatch_stop = stop
    stop = current_stop_event() or stop
    _retry_control_io(lease.check, stop=stop)
    aux = _aux_job_lease.get()
    if aux is not None:
        _retry_control_io(aux.check, stop=stop)
        env = dict(env, CAF_SLOW_LEASE=aux.identity())
    args = list(cmd.args)
    flag = next((f for f in ("--out_json", "--out_h5", "--out_pt", "--output_dir") if f in args), None)
    if not flag or cmd.module == "caf_vla.train_stage1_slow":
        run_streaming(cmd, env, log, dispatch_stop)
        _retry_control_io(lease.check, stop=stop)
        if aux is not None:
            _retry_control_io(aux.check, stop=stop)
        return
    pos = args.index(flag) + 1
    target = Path(args[pos])
    temp = target.with_name(f".{lease.attempt_id}.{target.name}")
    args[pos] = str(temp)
    failures = None
    if "--save_failed_dir" in args:
        index = args.index("--save_failed_dir") + 1
        failures = Path(args[index])
        traces = temp.with_suffix(".traces")
        args[index] = str(traces)
    calibration = flag == "--out_json" and "space_style" in args and "--space_calib_json" not in args
    if calibration:
        original = target.with_suffix(".space_calib.json")
        staged = temp.with_suffix(".space_calib.json")
        if original.exists():
            shutil.copyfile(original, staged)
    pairs = [(temp, target)]
    if calibration:
        pairs.insert(0, (staged, original))
    if flag == "--out_h5":
        suffix = ".json" if target.suffix == ".npy" else ".c1.json"
        pairs.append((temp.with_suffix(suffix), target.with_suffix(suffix)))
    if flag == "--out_pt":
        pairs.append((temp.with_suffix(".meta.json"), target.with_suffix(".meta.json")))
    scratch = _feature_scratch(cmd, target, env) if flag == "--out_h5" else None
    published = None
    try:
        if scratch is not None:
            from caf_vla import ckpt_io
            local = scratch[0] / target.name
            args[pos] = str(local)
            env = dict(env, CAF_FEATURE_ORIGIN=str(temp))
        if flag == "--out_pt" and target.exists():
            try:
                os.link(target, temp)
            except OSError as exc:
                if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
                shutil.copy2(target, temp)
        run_streaming(replace(cmd, args=tuple(args)), env, log, dispatch_stop)
        if stop.is_set():
            raise InterruptedError(cmd.module)
        if scratch is not None:
            from_sidecar = local.with_suffix(suffix)
            if (not from_sidecar.is_file() or not from_sidecar.stat().st_size
                    or not local.is_file() or not local.stat().st_size):
                raise RuntimeError("Incomplete local feature output")
            _upload_feature(local, temp, stop)
            shutil.copyfile(from_sidecar, pairs[1][0])
        if calibration:
            report = read_json(temp)
            report["space_calib_json"] = str(original)
            write_json(temp, report, lease=lease)
        if flag == "--output_dir":
            target.mkdir(parents=True, exist_ok=True)
            files = sorted(temp.iterdir(), key=lambda p: p.name == "STAGE2_COMPLETE.json")
            pairs = [(path, target / path.name) for path in files]
        cancel_path = current_cancel_file()
        if failures and traces.is_dir():
            trace_paths = iter(traces.iterdir())
            while batch := list(islice(trace_paths, 8)):
                with _publication_fence((lease, aux), cancel_path, stop):
                    failures.mkdir(parents=True, exist_ok=True)
                    for trace in batch:
                        os.replace(trace, failures / trace.name)
            traces.rmdir()
        with _publication_fence((lease, aux), cancel_path, stop):
            for src, dst in pairs:
                if scratch is not None or src.is_file():
                    os.replace(src, dst)
            if scratch is not None:
                with contextlib.suppress(OSError):
                    published = ckpt_io._stat_sig(target)
        if published is not None:
            try:
                from caf_vla.local_features import adopt_feature_file
                adopt_feature_file(target, local, published)
            except (OSError, RuntimeError, ValueError) as exc:
                with contextlib.suppress(OSError, ValueError):
                    print(f"[PERF] phase=feature_cache_miss reason={type(exc).__name__}", flush=True)
    finally:
        if scratch is not None:
            scratch[1].close()
        if flag == "--out_h5":
            temp.with_suffix(temp.suffix + ".tmp").unlink(missing_ok=True)
            for orphan in temp.parent.glob(f".{temp.name}.*"):
                if orphan.is_file() or orphan.is_symlink():
                    orphan.unlink(missing_ok=True)
        if flag != "--output_dir":
            for src, _ in pairs:
                src.unlink(missing_ok=True)
        for folder in (temp if flag == "--output_dir" else None, traces if failures else None):
            if folder and folder.is_dir() and not folder.is_symlink():
                shutil.rmtree(folder, ignore_errors=True)


@dataclass(frozen=True)
class MixedJob:
    stage: str
    key: str
    action: object
    width: int = 1
    outputs: object = None
    after: object = None
    refresh: bool = False
    inputs_digest: object = None
    deps: tuple[tuple[str, str], ...] = ()
    share_fast_gpu: bool = False


def _run_fast_variants(commands, record, dispatch, prepare, partner_env, env, log, stop, lease):
    if len(commands) < 2:
        for cmd in commands:
            dispatch(cmd)
            record(cmd)
        return

    sample = next((c for c in commands if "--no_wrist_vis" not in c.args), commands[0])
    prepare(sample)
    print(f"[SCHEDULE] job={log.stem} fast_variants={len(commands)} fast_per_gpu=2", flush=True)
    first = dict(env, CAF_GPU_SHARED="1")
    second = dict(partner_env(), CAF_GPU_SHARED="1", CAF_JOB_LEASE=env["CAF_JOB_LEASE"])
    other_log = log.with_suffix(".fast2.log")

    def run(cmd, launch_env, logfile):
        _run_attempt(cmd, launch_env, logfile, stop, lease)
        record(cmd)

    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(0, len(commands) - 1, 2):
            other = pool.submit(copy_context().run, run, commands[i + 1], second, other_log)
            run(commands[i], first, log)
            other.result()
    if len(commands) % 2:
        dispatch(commands[-1])
        record(commands[-1])


class Queue:
    def __init__(self, root, ids, env):
        self.root = root
        self.ids = ids
        self.env = env
        self.control = root / "cluster_queue"
        self.stop = threading.Event()
        self.interrupt = threading.Event()
        self.fresh = os.environ.get("CAF_FRESH_INPUTS") == "1"
        self.contract_sha = None
        self.run_uuid = None
        self.rank_lease = None

    def request_interrupt(self, *_):
        self.interrupt.set()
        self.stop.set()

    def _claim_job(self, path):
        if self.fresh:
            return _try_claim_soft(path, stale_after=float("inf"), interval=None)
        return _try_claim_soft(path, on_lost=self.stop.set)

    def cancel(self):
        self.stop.set()
        if self.run_uuid:
            cancel_path = self.control / f"cancel_{self.run_uuid}.json"
            fence = self.rank_lease.fence if self.rank_lease else lambda: _lease_guard(cancel_path)
            with contextlib.suppress(LeaseLost):
                write_json(cancel_path, {"cancelled": True}, lease=self.rank_lease, fence=fence)

    def _publish_done(self, done, record, lease, cancel_path):
        write_json(
            done, record, lease=lease,
            fence=lambda: _publication_fence((lease,), cancel_path, self.interrupt),
        )

    def run(self, name, work, width=1, *, outputs=None, after=None, refresh=False, inputs_digest=None):
        jobs = list(work.items())
        folder = self.control / name
        folder.mkdir(parents=True, exist_ok=True)
        generation = self.run_uuid or uuid.uuid4().hex
        published = set()
        progress = threading.Condition()

        def _digest_for(key):
            if inputs_digest is None:
                return None
            if isinstance(inputs_digest, dict):
                fn = inputs_digest.get(key)
                return fn() if fn is not None else None
            return inputs_digest()

        def completed(done, key):
            if not done.is_file():
                return False
            digest = _digest_for(key)
            if not verify_job_outputs(done, self.contract_sha, digest, raise_on_io=True):
                return False
            try:
                return not refresh or read_json(done).get("run_uuid") == generation
            except FileNotFoundError:
                return False

        def worker(slot):
            ids = self.ids[slot : slot + width]
            pending = jobs.copy()
            io_errs = 0
            claim_errs = {}
            while pending and not self.stop.is_set():
                waiting = []
                with progress:
                    before = published.copy()
                for key, action in pending:
                    done = folder / (key + ".done")
                    if self.stop.is_set():
                        break
                    try:
                        is_done_pre = completed(done, key)
                        io_errs = 0
                    except OSError:
                        io_errs += 1
                        if io_errs >= 20:
                            raise
                        waiting.append((key, action))
                        continue
                    if is_done_pre:
                        continue
                    lock = folder / (key + ".lock")
                    with self._claim_job(lock) as (acquired, claim_err):
                        if claim_err is not None:
                            claim_errs[key] = claim_errs.get(key, 0) + 1
                            if claim_errs[key] >= 20:
                                raise claim_err
                            waiting.append((key, action))
                            continue
                        if not acquired:
                            waiting.append((key, action))
                            continue
                        if self.stop.is_set():
                            break
                        claim_errs.pop(key, None)
                        try:
                            is_done_in = completed(done, key)
                            io_errs = 0
                        except OSError:
                            io_errs += 1
                            if io_errs >= 20:
                                raise
                            waiting.append((key, action))
                            continue
                        if is_done_in:
                            continue
                        with acquired.fence():
                            done.unlink(missing_ok=True)
                        inputs_sha = _digest_for(key)
                        env = slot_env(ids, slot, self.env)
                        env["CAF_JOB_LEASE"] = acquired.identity()
                        log = self.root / "logs" / name / (key + ".log")
                        try:
                            scope = _job_lease.set(acquired)
                            s_scope = _job_stop_event.set(self.interrupt)
                            try:
                                result = action(lambda cmd: _run_attempt(cmd, env, log, self.stop, acquired))
                            finally:
                                _job_stop_event.reset(s_scope)
                                _job_lease.reset(scope)
                            if self.interrupt.is_set():
                                raise InterruptedError(name)
                            paths = outputs(key) if outputs else result
                            paths = tuple(paths or ())
                            sizes = _retry_control_io(lambda: output_sizes(self.root, paths), stop=self.interrupt)
                            if not sizes:
                                raise ValueError(f"No job output for {name}/{key}")
                            if inputs_sha is not None and _digest_for(key) != inputs_sha:
                                raise RuntimeError(f"Inputs changed during {name}/{key}")
                            out_shas = _retry_control_io(
                                lambda: output_shas(self.root, (self.root / rel for rel in sizes)), stop=self.interrupt,
                            )
                            record = dict(finished=time.time(), host=socket.gethostname(), slot=slot,
                                          contract_sha=self.contract_sha, run_uuid=generation,
                                          attempt_id=acquired.attempt_id, outputs=sizes)
                            if out_shas:
                                record["output_sha256"] = out_shas
                            if inputs_sha is not None:
                                record["inputs_sha"] = inputs_sha
                            self._publish_done(done, record, acquired, current_cancel_file())
                        except BaseException:
                            self.stop.set()
                            raise
                    with progress:
                        published.add(key)
                        progress.notify_all()
                    if after:
                        after(key)
                pending = waiting
                if pending:
                    watched = {key for key, _ in pending} - before
                    if not watched or workers == 1 or io_errs or claim_errs:
                        self.stop.wait(2)
                    else:
                        deadline = time.monotonic() + 2.0
                        with progress:
                            while published.isdisjoint(watched) and not self.stop.is_set():
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    break
                                progress.wait(min(remaining, 0.25))

        if width > len(self.ids) or len(self.ids) % width:
            raise ValueError("Requested slot does not fit this node")

        def run_worker(slot):
            try:
                worker(slot)
            except BaseException:
                self.cancel()
                raise

        workers = min(len(jobs), len(self.ids) // width)
        if workers:
            with ThreadPoolExecutor(workers) as pool:
                futures = [pool.submit(run_worker, i * width) for i in range(workers)]
                for future in futures:
                    future.result()
        if self.stop.is_set():
            raise InterruptedError(name)

    def run_mixed(self, items):
        items = list(items)
        if not items:
            return
        n_local = len(self.ids)
        item_map = {}
        for it in items:
            ident = (it.stage, it.key)
            if ident in item_map:
                raise ValueError(f"Duplicate mixed job {it.stage}/{it.key}")
            if it.width < 1 or it.width > n_local or (n_local % it.width):
                raise ValueError(f"Requested slot width {it.width} does not fit this node ({n_local} GPUs)")
            item_map[ident] = it
        in_deg = {ident: 0 for ident in item_map}
        children = {ident: [] for ident in item_map}
        for ident, it in item_map.items():
            for dep in it.deps:
                if dep in item_map:
                    in_deg[ident] += 1
                    children[dep].append(ident)
        q_dag = collections.deque([ident for ident, deg in in_deg.items() if deg == 0])
        visited = 0
        while q_dag:
            cur = q_dag.popleft()
            visited += 1
            for nxt in children[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q_dag.append(nxt)
        if visited != len(item_map):
            raise ValueError("Cycle detected in mixed job dependencies")
        for st_name in sorted({it.stage for it in items}):
            (self.control / st_name).mkdir(parents=True, exist_ok=True)
        generation = self.run_uuid or uuid.uuid4().hex
        cond = threading.Condition()
        free_slots = list(range(n_local))
        wide_jobs = [it for it in items if it.width > 1]
        dual_fast = self.env.get("CAF_FAST_PER_GPU") == "2" and (
            self.env.get("CAF_COSCHEDULE_CSDW") == "1"
            or all(it.stage.startswith("slow_csdw_") for it in wide_jobs)
        )
        packing = dual_fast and any(it.width == 1 and (it.share_fast_gpu or
                                     (wide_jobs and it.stage == "benchmark_train")) for it in items)
        if any(it.share_fast_gpu or it.stage == "benchmark_train" for it in items):
            print(f"[SCHEDULE] local_gpus={n_local} fast_per_gpu={2 if dual_fast else 1}", flush=True)
        shared_slots = {}
        done_ids = set()
        running_ids = set()
        claim_backoff = {}
        claim_io_errs = {}
        errors = []
        from caf_vla.local_features import WristPool

        wrist_pool = WristPool()
        threads = []
        state_epoch = 0

        def _digest_for(it):
            return it.inputs_digest() if it.inputs_digest is not None else None

        def _ext_dep_done(st, k):
            done = self.control / st / f"{k}.done"
            return done.is_file() and verify_job_outputs(done, self.contract_sha, raise_on_io=True, reuse_fast=reuse_fast)

        def _deps_ready(it, done_snap=None):
            if done_snap is None:
                with cond:
                    done_snap = set(done_ids)
            for dep in it.deps:
                if dep in item_map:
                    if dep not in done_snap:
                        return False
                elif not _ext_dep_done(dep[0], dep[1]):
                    return False
            return True

        reuse_fast = (self.env.get("CAF_LOCAL_FAST_TRAIN") == "1"
                      and self.env.get("CAF_FAST_VERIFY", "1") == "1"
                      and (self.env.get("CAF_RESUME_PREBUILT") == "1"
                           or self.env.get("CAF_FRESH_INPUTS") == "1"))

        def _check_completed(it):
            done = self.control / it.stage / f"{it.key}.done"
            if not done.is_file():
                return False
            if it.refresh:
                try:
                    doc = read_json(done)
                    if not isinstance(doc, dict) or doc.get("run_uuid") != generation:
                        return False
                except (FileNotFoundError, ValueError):
                    return False
            return verify_job_outputs(done, self.contract_sha, _digest_for(it), raise_on_io=True,
                                      reuse_fast=reuse_fast)

        def _lock_is_live(it):
            lock = self.control / it.stage / f"{it.key}.lock"
            try:
                st = lock.stat()
            except OSError:
                return False
            return self.fresh or (time.time() - st.st_mtime) <= 600.0

        def _alloc_gpus(width):
            if len(free_slots) < width:
                return None
            free_set = set(free_slots)
            for base in range(0, n_local, width):
                block = list(range(base, base + width))
                if all(i in free_set for i in block):
                    for i in block:
                        free_slots.remove(i)
                    return block
            for idx in range(len(free_slots) - width + 1):
                if free_slots[idx + width - 1] - free_slots[idx] == width - 1:
                    block = free_slots[idx : idx + width]
                    del free_slots[idx : idx + width]
                    return block
            block = free_slots[:width]
            del free_slots[:width]
            return block

        def _drain_block(width):
            def cost(block):
                loads = [0 if i in free_slots else len(shared_slots.get(i, (i,))) for i in block]
                return max(loads), sum(loads), -loads.count(0)

            blocks = (range(i, i + width) for i in range(n_local - width + 1))
            return min(blocks, key=cost)

        def _reserve(it, draining):
            if it.width == 1 and packing:
                gpu = next((i for i in free_slots if i not in draining), None)
                if gpu is not None:
                    free_slots.remove(gpu)
                    if not it.share_fast_gpu:
                        return [gpu], gpu
                    shared_slots[gpu] = {gpu}
                    return [gpu], gpu
                if not it.share_fast_gpu:
                    return None
                for gpu, slots in shared_slots.items():
                    if gpu not in draining and len(slots) == 1:
                        slot = gpu if gpu not in slots else gpu + n_local
                        slots.add(slot)
                        return [gpu], slot
                return None
            if draining:
                return None
            block = _alloc_gpus(it.width)
            return (block, block[0]) if block else None

        def _return_slots(alloc, slot_id):
            gpu = alloc[0]
            if gpu in shared_slots:
                shared_slots[gpu].remove(slot_id)
                if shared_slots[gpu]:
                    return
                del shared_slots[gpu]
            free_slots.extend(alloc)
            free_slots.sort()

        def _run_worker(it, alloc, slot_id):
            nonlocal state_epoch
            ident = (it.stage, it.key)
            folder = self.control / it.stage
            done = folder / f"{it.key}.done"
            lock = folder / f"{it.key}.lock"
            gpu_ids = [self.ids[i] for i in alloc]
            alloc_released = False
            reused = _resumed_weights.set({} if reuse_fast else None)

            def _release_alloc():
                nonlocal alloc_released, state_epoch
                with cond:
                    if not alloc_released:
                        _return_slots(alloc, slot_id)
                        running_ids.discard(ident)
                        alloc_released = True
                        state_epoch += 1
                        cond.notify_all()

            try:
                with self._claim_job(lock) as (acquired, claim_err):
                    if claim_err is not None:
                        with cond:
                            c_cnt = claim_io_errs.get(ident, 0) + 1
                            claim_io_errs[ident] = c_cnt
                            if c_cnt < 20:
                                claim_backoff[ident] = time.monotonic() + min(15.0, 2.0 * c_cnt)
                                return
                        raise claim_err
                    if not acquired:
                        with cond:
                            claim_backoff[ident] = time.monotonic() + 2.0
                        return
                    with cond:
                        claim_io_errs.pop(ident, None)
                    if self.stop.is_set():
                        return
                    chk_ok = None
                    for _ci in range(5):
                        try:
                            chk_ok = _check_completed(it)
                            break
                        except OSError:
                            if _ci < 4:
                                self.stop.wait(0.5)
                            else:
                                with cond:
                                    claim_backoff[ident] = time.monotonic() + 2.0
                                return
                    if chk_ok:
                        with cond:
                            done_ids.add(ident)
                        return
                    with acquired.fence():
                        done.unlink(missing_ok=True)
                    inputs_sha = _digest_for(it)
                    env = slot_env(gpu_ids, slot_id, self.env)
                    if packing and it.share_fast_gpu and it.width == 1:
                        env["CAF_GPU_SHARED"] = "1"
                    env["CAF_JOB_LEASE"] = acquired.identity()
                    log = self.root / "logs" / it.stage / f"{it.key}.log"
                    scope = _job_lease.set(acquired)
                    s_scope = _job_stop_event.set(self.interrupt)
                    try:
                        group = (it.stage == "benchmark_train" and self.env.get("CAF_LOCAL_FAST_TRAIN") == "1"
                                 and _checkpoint_staging_enabled(env))
                        if group:
                            from caf_vla.ckpt_io import launch_checkpoint_pin
                            from caf_vla.local_features import stage_group_inputs
                            seen = set()
                        active_anchor = None

                        def prepare(cmd):
                            nonlocal active_anchor
                            if group and "--anchor_cache_h5" in cmd.args and "--reference_fast" not in cmd.args:
                                anchor = cmd.args[cmd.args.index("--anchor_cache_h5") + 1]
                                if active_anchor != anchor:
                                    pins.close()
                                    pins.enter_context(launch_checkpoint_pin())
                                    seen.clear()
                                    active_anchor = anchor
                                stage_group_inputs(cmd, ROOT, seen, self.stop)

                        def dispatch(cmd):
                            prepare(cmd)
                            with wrist_pool.use(cmd, env, ROOT) as launch_env:
                                return _run_attempt(cmd, launch_env, log, self.stop, acquired)

                        if dual_fast and it.stage == "benchmark_train" and it.width == 1 and not it.share_fast_gpu:
                            def fast_variants(commands, record):
                                _run_fast_variants(
                                    commands, record, dispatch, prepare,
                                    lambda: slot_env(gpu_ids, slot_id + n_local, self.env), env, log, self.stop, acquired,
                                )

                            dispatch.fast_variants = fast_variants
                        with contextlib.ExitStack() as pins:
                            result = it.action(dispatch)
                    finally:
                        _job_stop_event.reset(s_scope)
                        _job_lease.reset(scope)
                    if self.interrupt.is_set():
                        raise InterruptedError(it.stage)
                    paths = it.outputs(it.key) if callable(it.outputs) else (it.outputs if it.outputs is not None else result)
                    paths = tuple(paths or ())
                    sizes = _retry_control_io(lambda: output_sizes(self.root, paths), stop=self.interrupt)
                    if not sizes:
                        raise ValueError(f"No job output for {it.stage}/{it.key}")
                    if inputs_sha is not None and _digest_for(it) != inputs_sha:
                        raise RuntimeError(f"Inputs changed during {it.stage}/{it.key}")
                    out_shas = _retry_control_io(
                        lambda: output_shas(self.root, (self.root / rel for rel in sizes)), stop=self.interrupt,
                    )
                    record = dict(
                        finished=time.time(),
                        host=socket.gethostname(),
                        slot=slot_id,
                        contract_sha=self.contract_sha,
                        run_uuid=generation,
                        attempt_id=acquired.attempt_id,
                        outputs=sizes,
                    )
                    if out_shas:
                        record["output_sha256"] = out_shas
                    if inputs_sha is not None:
                        record["inputs_sha"] = inputs_sha
                    self._publish_done(done, record, acquired, current_cancel_file())
                with cond:
                    done_ids.add(ident)
                    claim_backoff.pop(ident, None)
                _release_alloc()
                if it.after is not None:
                    it.after(it.key)
            except BaseException as exc:
                with cond:
                    errors.append(exc)
                self.cancel()
            finally:
                _resumed_weights.reset(reused)
                _release_alloc()

        pending = list(items)
        backfilled = set()
        waiting_wide = set()
        poll_io_errs = 0
        try:
            while pending and not self.stop.is_set():
                threads = [t for t in threads if t.is_alive()]
                with cond:
                    if errors:
                        break
                    ep_start = state_epoch
                next_pending = []
                iter_io_err = False
                for it in pending:
                    ident = (it.stage, it.key)
                    with cond:
                        is_done = ident in done_ids
                        is_running = ident in running_ids
                    if is_done:
                        continue
                    if not is_running:
                        try:
                            if _deps_ready(it) and _check_completed(it):
                                with cond:
                                    done_ids.add(ident)
                                continue
                        except OSError:
                            iter_io_err = True
                            next_pending.append(it)
                            continue
                    next_pending.append(it)
                if iter_io_err:
                    poll_io_errs += 1
                    if poll_io_errs >= 20:
                        raise OSError("Persistent NAS I/O error verifying mixed queue job outputs")
                else:
                    poll_io_errs = 0
                pending = next_pending
                if not pending or self.stop.is_set():
                    break
                launched = False
                now_mono = time.monotonic()
                waiting_pair = None
                draining = set()
                with cond:
                    ready_snapshot = set(done_ids) if packing and wide_jobs else None
                if waiting_wide:
                    pending.sort(key=lambda job: (job.stage, job.key) not in waiting_wide)
                for it in pending:
                    if self.stop.is_set():
                        break
                    ident = (it.stage, it.key)
                    with cond:
                        if errors or ident in done_ids or ident in running_ids:
                            continue
                        if now_mono < claim_backoff.get(ident, 0.0):
                            continue
                        n_free = len(free_slots)
                        if packing and not wide_jobs and len(running_ids) >= 2 * n_local:
                            break
                    if n_free == 0 and not packing:
                        break
                    try:
                        if not _deps_ready(it, ready_snapshot):
                            continue
                    except OSError:
                        poll_io_errs += 1
                        if poll_io_errs >= 20:
                            raise
                        continue
                    if _lock_is_live(it):
                        continue
                    if waiting_pair is not None:
                        if n_free >= 2:
                            break
                        if it.width != 1:
                            continue
                    if it.width > n_free and not packing:
                        if it.stage == "slow_csdw_2" and it.width == 2 and ident not in backfilled:
                            waiting_pair = ident
                            continue
                        break
                    with cond:
                        if errors or ident in done_ids or ident in running_ids:
                            continue
                        if waiting_pair is not None and len(free_slots) >= 2:
                            break
                        if packing and it.width > 1:
                            block = _drain_block(it.width)
                            if not all(i in free_slots for i in block):
                                waiting_wide.add(ident)
                                if not draining:
                                    draining.update(block)
                                continue
                        if packing and it.width == 1 and not it.share_fast_gpu and not free_slots and not draining:
                            gpu = next((i for i, slots in shared_slots.items() if len(slots) == 1), None)
                            if gpu is not None:
                                draining.add(gpu)
                            continue
                        reservation = _reserve(it, draining)
                        if reservation is None:
                            continue
                        alloc, slot_id = reservation
                        if waiting_pair is not None:
                            backfilled.add(waiting_pair)
                        running_ids.add(ident)
                        state_epoch += 1
                    t = threading.Thread(target=_run_worker, args=(it, alloc, slot_id), daemon=False)
                    try:
                        t.start()
                    except BaseException:
                        with cond:
                            _return_slots(alloc, slot_id)
                            running_ids.discard(ident)
                            state_epoch += 1
                            cond.notify_all()
                        raise
                    threads.append(t)
                    launched = True
                if not launched:
                    with cond:
                        if errors or self.stop.is_set():
                            break
                        if state_epoch == ep_start:
                            cond.wait(timeout=2.0)
        except BaseException:
            self.cancel()
            raise
        finally:
            for t in threads:
                t.join()
            wrist_pool.close()
        if errors:
            raise errors[0]
        if self.stop.is_set():
            raise InterruptedError("run_mixed")


_SWANLAB_INIT_LOCK = threading.Lock()
_SWANLAB_RETRY_DELAYS = (1.0, 3.0)


def _transient_tracking_error(exc):
    for error in (exc, exc.__cause__, exc.__context__):
        if error is None:
            continue
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status in (408, 429) or 500 <= status <= 599
        if isinstance(error, (TimeoutError, ConnectionError, socket.gaierror)) or type(error).__name__ in (
            "ConnectTimeout", "ReadTimeout", "ConnectionError", "ProxyError",
        ):
            return True
        if type(error) is RuntimeError:
            message = str(error)
            status_match = re.search(r"\b(?:http|status|status_code|status code)\s*[:=]?\s*([1-5][0-9]{2})\b", message, re.I)
            if status_match is not None:
                status = int(status_match.group(1))
                return status in (408, 429) or 500 <= status <= 599
            if re.search(r"\b(?:522|timeout|timed out)\b", message, re.I):
                return True
    return False


def _is_fs_log_dir_error(exc):
    if not isinstance(exc, OSError):
        return False
    if getattr(exc, "errno", None) is None:
        return False
    if getattr(exc, "request", None) is not None or getattr(exc, "response", None) is not None:
        return False
    if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror, socket.herror)):
        return False
    for cls in type(exc).__mro__:
        mod = getattr(cls, "__module__", "") or ""
        if mod.startswith(("requests", "urllib", "httpx", "http", "ssl")):
            return False
    if _transient_tracking_error(exc):
        return False
    return True


class _DirectTracker:
    def __init__(self, *, project, name, log_dir, config=None, enabled=True, retry_online=False):
        self._run = None
        self._backend = None
        self._send_failed = False
        if not enabled:
            return
        if (
            os.environ.get("SWANLAB_DISABLED", "").strip().lower() in ("1", "true", "yes")
            or os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes")
        ):
            return
        api_key = os.environ.get("SWANLAB_API_KEY", "").strip()
        raw_mode = os.environ.get("SWANLAB_MODE", "").strip().lower()
        if raw_mode == "disabled":
            return
        if raw_mode in ("cloud", "online"):
            mode = "online"
        elif raw_mode in ("offline", "local"):
            mode = raw_mode
        else:
            mode = "online" if api_key else "offline"
        try:
            import swanlab
        except Exception:
            print("[SWANLAB] state=unavailable reason=sdk_import", flush=True)
            return
        base_sdir = Path(os.environ.get("SWANLAB_LOG_DIR", "").strip() or (Path(log_dir) / "swanlog"))
        safe_nm = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")[:64] or "run"
        sdir = base_sdir / f"{safe_nm}_{os.getpid()}"
        using_local_fallback_dir = False

        def _switch_to_local_sdir():
            nonlocal sdir, using_local_fallback_dir
            if using_local_fallback_dir:
                return False
            uid = os.getuid() if hasattr(os, "getuid") else 0
            fb_dir = Path(tempfile.gettempdir()) / f"swanlab_fallback_{uid}" / f"{safe_nm}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
            fb_dir.mkdir(parents=True, exist_ok=True)
            sdir = fb_dir
            using_local_fallback_dir = True
            print(f"[SWANLAB] state=log_dir_fallback dir={sdir}", flush=True)
            return True

        try:
            sdir.mkdir(parents=True, exist_ok=True)
        except OSError:
            try:
                _switch_to_local_sdir()
            except OSError:
                print("[SWANLAB] state=unavailable reason=log_dir", flush=True)
                return
        os.environ.setdefault("SWANLAB_ON_ONLINE_ERROR", "offline")
        if (
            mode == "online"
            and os.environ.get("SWANLAB_SKIP_NET_PROBE", "0").strip() != "1"
            and getattr(swanlab, "__file__", None)
            and not api_key
            and not (Path.home() / ".swanlab").exists()
        ):
            print("[SWANLAB] state=fallback reason=no_credentials", flush=True)
            mode = "offline"

        tracking_id = uuid.uuid4().hex[:16] if retry_online and mode == "online" else None

        def _active_run():
            try:
                has_run = getattr(swanlab, "has_run", None)
                if callable(has_run):
                    return bool(has_run())
                return swanlab.get_run() is not None
            except RuntimeError as exc:
                if str(exc).lower().startswith("no active run"):
                    return False
                return None
            except Exception:
                return None

        legacy = False

        def _try_init(m):
            nonlocal legacy
            if m == "online" and api_key and hasattr(swanlab, "login"):
                try:
                    swanlab.login(api_key=api_key, save=False)
                except TypeError:
                    swanlab.login(api_key=api_key)
            kw = dict(
                project=os.environ.get("SWANLAB_PROJECT", "") or str(project),
                name=str(name),
                log_dir=str(sdir),
                config=dict(config) if isinstance(config, dict) else {},
                mode=m,
                reinit=True,
                on_online_error="raise" if m == "online" and retry_online else "offline",
            )
            if m == "online" and tracking_id:
                kw.update(id=tracking_id, resume="allow")
            try:
                return swanlab.init(**kw)
            except TypeError as exc:
                if "unexpected keyword argument" not in str(exc) or _active_run():
                    raise
                legacy = True
                kw_leg = dict(
                    project=kw["project"],
                    experiment_name=kw["name"],
                    logdir=kw["log_dir"],
                    config=kw["config"],
                    mode=kw["mode"],
                )
                try:
                    return swanlab.init(**kw_leg)
                except TypeError as exc:
                    if "unexpected keyword argument 'logdir'" not in str(exc) or _active_run():
                        raise
                    kw_leg.pop("logdir", None)
                    return swanlab.init(**kw_leg)

        if not _SWANLAB_INIT_LOCK.acquire(blocking=False):
            print("[SWANLAB] state=unavailable reason=sdk_initializing", flush=True)
            return
        try:
            if _active_run():
                print("[SWANLAB] state=unavailable reason=sdk_run_active", flush=True)
                return
            modes = (mode, "offline") if mode == "online" else (mode,)
            for attempt_mode in modes:
                delays = _SWANLAB_RETRY_DELAYS if attempt_mode == "online" and retry_online else ()
                for attempt in range(len(delays) + 1):
                    try:
                        self._run = _try_init(attempt_mode)
                        if self._run is None:
                            raise RuntimeError("SDK init returned no run")
                    except Exception as exc:
                        active = _active_run()
                        if active or (retry_online and attempt_mode == "online" and active is None):
                            print("[SWANLAB] state=unavailable reason=sdk_run_state", flush=True)
                            return
                        if _is_fs_log_dir_error(exc):
                            try:
                                if _switch_to_local_sdir():
                                    self._run = _try_init(attempt_mode)
                                    if self._run is not None:
                                        self._backend = swanlab
                                        print(f"[SWANLAB] state=initialized requested_mode={attempt_mode}", flush=True)
                                        return
                            except Exception as retry_exc:
                                exc = retry_exc
                                active = _active_run()
                                if active or (retry_online and attempt_mode == "online" and active is None):
                                    print("[SWANLAB] state=unavailable reason=sdk_run_state", flush=True)
                                    return
                        if not legacy and attempt < len(delays) and _transient_tracking_error(exc):
                            print(f"[SWANLAB] state=retrying phase=init attempt={attempt + 1}", flush=True)
                            time.sleep(delays[attempt])
                            continue
                        print(f"[SWANLAB] state=init_failed mode={attempt_mode}", flush=True)
                        break
                    self._backend = swanlab
                    print(f"[SWANLAB] state=initialized requested_mode={attempt_mode}", flush=True)
                    return
        finally:
            _SWANLAB_INIT_LOCK.release()

    def _send(self, payload, step=None):
        try:
            log_fn = getattr(self._run, "log", None) or getattr(self._backend, "log", None)
            if not callable(log_fn):
                raise RuntimeError("SDK log unavailable")
            if step is None:
                log_fn(payload)
            else:
                log_fn(payload, step=int(step))
        except Exception:
            if not self._send_failed:
                print("[SWANLAB] state=send_failed", flush=True)
            self._send_failed = True
        else:
            if self._send_failed:
                print("[SWANLAB] state=send_recovered", flush=True)
            self._send_failed = False

    def log(self, metrics, step=None):
        if self._run is None or not isinstance(metrics, dict):
            return
        payload = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                payload[str(key)] = int(value)
            elif isinstance(value, (int, float)):
                fv = float(value)
                if math.isfinite(fv):
                    payload[str(key)] = fv
        if payload:
            self._send(payload, step)

    def log_summary(self, data):
        if self._run is None or not isinstance(data, dict):
            return
        flat = {}
        str_items = {}
        for k, v in data.items():
            if isinstance(v, bool):
                flat[str(k)] = int(v)
            elif isinstance(v, (int, float)):
                fv = float(v)
                if math.isfinite(fv):
                    flat[str(k)] = fv
            elif isinstance(v, str):
                str_items[str(k)] = v
        summary_obj = getattr(self._run, "summary", None)
        if summary_obj is not None:
            for k, v in {**flat, **str_items}.items():
                try:
                    summary_obj[k] = v
                except Exception:
                    pass
        payload = dict(flat)
        if str_items and self._backend is not None:
            text_cls = getattr(self._backend, "Text", None)
            if callable(text_cls):
                for k, v in str_items.items():
                    try:
                        payload[k] = text_cls(v, caption=k)
                    except Exception:
                        pass
        if payload:
            self._send(payload)

    def log_table(self, key, columns, rows):
        if self._run is None or not rows:
            return
        try:
            cols = [str(c) for c in columns]
            header = "| " + " | ".join(cols) + " |"
            sep = "| " + " | ".join("---" for _ in cols) + " |"
            body = ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
            md = "\n".join([header, sep, *body])
            text_cls = getattr(self._backend, "Text", None) if self._backend is not None else None
            val = text_cls(md, caption=str(key)) if callable(text_cls) else md
            self._send({str(key): val})
        except Exception:
            pass

    def finish(self):
        if self._run is None:
            return
        try:
            fin_fn = getattr(self._run, "finish", None) or getattr(self._backend, "finish", None)
            if callable(fin_fn):
                fin_fn()
        except Exception:
            pass
        self._run = None
        self._backend = None


def _is_swanlab_online_mode():
    if (
        os.environ.get("SWANLAB_DISABLED", "").strip().lower() in ("1", "true", "yes")
        or os.environ.get("WANDB_DISABLED", "").strip().lower() in ("1", "true", "yes")
    ):
        return False
    raw_mode = os.environ.get("SWANLAB_MODE", "").strip().lower()
    if raw_mode == "disabled":
        return False
    if raw_mode in ("online", "cloud"):
        return True
    if raw_mode in ("offline", "local"):
        return False
    return bool(os.environ.get("SWANLAB_API_KEY", "").strip())


def OptionalWandbRun(**options):
    if options.get("enabled", True) and os.environ.get("SWANLAB_ASYNC") == "1" and _is_swanlab_online_mode():
        from scripts.async_tracking import AsyncTracker

        return AsyncTracker(_DirectTracker, dict(options, retry_online=True))
    return _DirectTracker(**options)


OptionalSwanLabRun = OptionalWandbRun


if __name__ == "__main__":
    from huggingface_hub import HfApi

    try:
        batch = [(Path(p), remote, digest) for p, remote, digest in json.load(sys.stdin.buffer)]
        upload_batch(HfApi(token=os.environ["HF_TOKEN"]), batch,
                     Lease.from_identity(os.environ["CAF_UPLOAD_LEASE"]))
    except (PrivacyError, ArtifactMismatch) as exc:
        print(redact(str(exc)), file=sys.stderr)
        raise SystemExit(20 if isinstance(exc, PrivacyError) else 21) from None
    except Exception as exc:
        raise SystemExit(redact(str(exc))) from None
