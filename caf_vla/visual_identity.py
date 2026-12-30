import json
import os
from pathlib import Path
import re


def visual_source(extractor, slow_sha):
    if not re.fullmatch("[a-f0-9]{64}", slow_sha):
        raise ValueError("A bound Slow checkpoint is required")
    return json.dumps({
        "slow": slow_sha,
        "tap": extractor.visual_tap,
        "layout": extractor.token_layout,
        "index": extractor.deepstack_idx,
        "stop": extractor.stop_layer,
        "patch": extractor.patch_size,
        "merge": extractor.merge_size,
        "temporal": extractor.temporal_patch_size,
        "tokens": extractor.num_tokens_256,
        "width": extractor.out_dim,
        "mean": extractor.img_mean.flatten().tolist(),
        "std": extractor.img_std.flatten().tolist(),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _needs_legacy(folder, anchor):
    if anchor:
        other = folder / "wrist.json"
        if other.is_file() and not json.loads(other.read_text(encoding="utf-8")).get("visual_source_v1"):
            return True
    else:
        other = folder / "anchor.h5"
        if other.is_file():
            import h5py

            with h5py.File(other, "r") as hf:
                if not hf.attrs.get("visual_source_v1"):
                    return True
    if folder.name == "motion_42" and folder.parent.parent.name == "features":
        candidates = folder.parents[2] / "results" / folder.parent.name / "cand"
        for receipt in candidates.glob("*/STAGE2_COMPLETE.json"):
            if not json.loads(receipt.read_text(encoding="utf-8")).get("visual_source_v1"):
                return True
    return False


def visual_metadata(extractor, slow_sha, output, *, anchor):
    key = "visual_prefix_sha256" if anchor else "deepstack_visual_sha256"
    if (os.environ.get("CAF_LOCAL_FAST_TRAIN") != "1"
            or os.environ.get("CAF_FAST_VERIFY", "1") != "1"
            or not re.fullmatch("[a-f0-9]{64}", slow_sha)):
        return {key: extractor.compute_prefix_weights_sha256()}
    result = {"visual_source_v1": visual_source(extractor, slow_sha)}
    try:
        bridge = _needs_legacy(Path(output).parent, anchor)
    except (OSError, ValueError, AttributeError):
        bridge = True
    if bridge:
        result[key] = extractor.compute_prefix_weights_sha256()
    return result


def cache_visual_source(attrs):
    source = str(attrs.get("visual_source_v1", ""))
    if source:
        info = json.loads(source)
        for field, key in (("slow", "slow_ckpt_sha256"), ("tap", "visual_tap"),
                           ("index", "deepstack_idx"), ("layout", "token_layout")):
            if key in attrs and info.get(field) != attrs[key]:
                raise ValueError("Visual source mismatch: " + key)
    return source


def same_visual(left_source, left_sha, right_source, right_sha):
    if left_source and right_source:
        return left_source == right_source
    if not left_source and not right_source and left_sha == right_sha == "":
        return True
    return bool(left_sha) and left_sha == right_sha


def require_online_visual(extractor, slow_sha, *records):
    expected = legacy = None
    for record, key in records:
        source = record.get("visual_source_v1")
        if source:
            if expected is None:
                expected = visual_source(extractor, slow_sha)
            if source != expected:
                raise ValueError("Visual source mismatch")
        else:
            if legacy is None:
                legacy = extractor.compute_prefix_weights_sha256()
            if not legacy or record.get(key) != legacy:
                raise ValueError("Visual prefix mismatch")
