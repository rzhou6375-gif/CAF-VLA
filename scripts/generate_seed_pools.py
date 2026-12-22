import json
from pathlib import Path

from caf_vla.eval_parallel import MIMICGEN_OFFICIAL_EVAL_MAX_STEPS, SEED_POOLS, verify_seed_pools_disjoint
from caf_vla.robocasa_adapter import RC24_TASKS


def generate_seed_pools(out_dir):
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    verify_seed_pools_disjoint()
    for pool, (first, last) in SEED_POOLS.items():
        if not pool.startswith(("mg12_", "rc24_")):
            continue
        tasks = RC24_TASKS if pool.startswith("rc24_") else MIMICGEN_OFFICIAL_EVAL_MAX_STEPS
        payload = {task: list(range(first, last + 1)) for task in sorted(tasks)}
        (folder / f"{pool}_seeds.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    generate_seed_pools(Path(__file__).resolve().parents[1] / "configs" / "eval_seeds")
