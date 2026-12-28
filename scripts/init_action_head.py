from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import torch
from caf_vla.ckpt_io import stage_ckpt_for_load
from caf_vla.precision import enforce_strict_fp32_no_tf32


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        buf = memoryview(bytearray(min(1 << 20, max(4096, os.fstat(f.fileno()).st_size))))
        while n := f.readinto(buf):
            h.update(buf[:n])
    return h.hexdigest()


def _state_dict_sha256(sd: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        h.update(str(k).encode("utf-8"))
        h.update(b"\x00")
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            h.update(str(t.dtype).encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            raw_u8 = t.as_strided((t.numel(),), (1,)).view(torch.uint8)
            h.update(memoryview(raw_u8.numpy()))
        else:
            h.update(repr(v).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _publish_sidecar(path, meta):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def init_payload_metadata(payload, config_sha256, seed):
    meta = payload.get("__caf_init_meta__", {})
    if meta.get("seed") != seed or meta.get("config_sha256") != config_sha256:
        raise RuntimeError("Action initialization seed/config mismatch")
    if not payload.get("state_dict") or not meta.get("state_sha256") or not meta.get("pt_state_sha256"):
        raise RuntimeError("Action initialization state_dict SHA mismatch")
    return meta


def published_init_metadata(payload, action_config, seed):
    meta = payload["__caf_init_meta__"]
    if not action_config or meta.get("seed") != seed or meta.get("action_config") != action_config:
        raise RuntimeError("Action initialization seed/config mismatch")
    if not isinstance(meta.get("publication_id"), str) or not payload.get("state_dict") or (
        "state_sha256" in meta or "pt_state_sha256" in meta or "config_sha256" in meta
    ):
        raise RuntimeError("Invalid published action initialization")
    return meta


def verify_init_payload(payload, config_sha256, seed):
    meta = init_payload_metadata(payload, config_sha256, seed)
    if _state_dict_sha256(payload["state_dict"]) != meta["pt_state_sha256"]:
        raise RuntimeError("Action initialization state_dict SHA mismatch")
    return meta


def build_seeded_framework(cfg, seed):
    from accelerate.utils import set_seed
    from starVLA.model.framework.base_framework import build_framework

    set_seed(int(seed))
    return build_framework(cfg)


def main() -> None:
    enforce_strict_fp32_no_tf32()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, required=True)
    parser.add_argument("--out_pt", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--starvla_root", type=str, default=os.environ.get("STARVLA_ROOT", "third_party/starVLA")
    )
    args = parser.parse_args()
    out_p = Path(args.out_pt)
    meta_p = out_p.with_suffix(".meta.json")
    if out_p.exists() and (not args.overwrite):
        payload = torch.load(stage_ckpt_for_load(out_p), map_location="cpu", weights_only=True)
        if os.environ.get("CAF_LOCAL_FAST_TRAIN") == "1" and "publication_id" in payload.get("__caf_init_meta__", {}):
            if args.starvla_root not in sys.path:
                sys.path.insert(0, args.starvla_root)
            from omegaconf import OmegaConf
            from starVLA.model.framework.share_tools import apply_config_compat

            cfg = apply_config_compat(OmegaConf.load(args.config_yaml))
            meta = published_init_metadata(payload, OmegaConf.to_container(cfg.framework.action_model, resolve=True), args.seed)
            _publish_sidecar(meta_p, meta)
            print(f"[init_head] Reusing shared initialization: {out_p}", flush=True)
            return
        meta = verify_init_payload(payload, _file_sha256(Path(args.config_yaml)), args.seed)
        sd, actual_sha = payload["state_dict"], meta["pt_state_sha256"]
        _publish_sidecar(meta_p, meta)
        print(
            f"[init_head] Verified existing ({len(sd)} tensors, sha={actual_sha[:16]}...): {out_p}",
            flush=True,
        )
        return
    if args.starvla_root not in sys.path:
        sys.path.insert(0, args.starvla_root)
    from omegaconf import OmegaConf
    from starVLA.model.framework.share_tools import apply_config_compat
    from caf_vla.starvla_slow import compute_module_state_sha256

    cfg = apply_config_compat(OmegaConf.load(args.config_yaml))
    if os.environ.get("CAF_BASE_VLM"):
        cfg.framework.qwenvl.base_vlm = os.environ["CAF_BASE_VLM"]
    assert (
        int(cfg.framework.action_model.state_dim) == 11
    ), f"Expected single-task state_dim=11, got {cfg.framework.action_model.state_dim}!"
    cfg.framework.qwenvl.base_vlm = str(stage_ckpt_for_load(cfg.framework.qwenvl.base_vlm))
    qwen_groot = build_seeded_framework(cfg, args.seed)
    sha = compute_module_state_sha256(qwen_groot.action_model)
    sd = {k: v.detach().cpu() for k, v in qwen_groot.action_model.state_dict().items()}
    pt_sha = _state_dict_sha256(sd)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f".{out_p.name}.{os.getpid()}.tmp")
    model_cfg = cfg.framework.action_model
    init_meta = {
        "load_vlact_pretrained_ditb": False,
        "vlact_pretrained_sha256": None,
        "ditb_boundary_init_std": None,
        "seed": args.seed,
        "action_hidden_dim": int(model_cfg.action_hidden_dim),
        "action_dim": int(model_cfg.action_dim),
        "state_dim": int(model_cfg.state_dim),
        "config_sha256": _file_sha256(Path(args.config_yaml)),
        "state_sha256": sha,
        "pt_state_sha256": pt_sha,
    }
    torch.save({"__caf_init_meta__": init_meta, "state_dict": sd}, tmp_p)
    os.replace(tmp_p, out_p)
    _publish_sidecar(meta_p, init_meta)
    print(
        f"[init_head] Saved shared 11D DiT-B init ({len(sd)} tensors, sha={sha[:16]}...) -> {out_p}",
        flush=True,
    )


if __name__ == "__main__":
    main()
