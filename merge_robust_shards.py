#!/usr/bin/env python3
"""Merge the per-seed output directories of one condition into one directory.

run_robustness5d_controlled_seeds.sh runs every (condition, seed) into
<prefix>_<condition>__s<seed>/. This script writes <prefix>_<condition>/ with the results
of all seeds. Before it merges, it checks that

  * each per-seed directory holds exactly the seed in its name;
  * tuned_model_provenance.json exists and is byte-identical in all of them;
  * resolved_config.json is identical apart from the top-level "seeds" field;
  * the LTE_* variables in environment.json are identical (CUDA_VISIBLE_DEVICES is
    assigned per process and is left out of the comparison).

The merged resolved_config.json and environment.json list all merged seeds.

    python merge_robust_shards.py --prefix robust_s3c5_cal \\
        --scenarios "main main_bonly timer_5" --seeds "101 102 103 104 105"
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Copied from the first per-seed directory after the checks.
SHARED_FILES = (
    "parameter_registry.csv",
    "feature_manifest_A.json",
    "feature_manifest_B.json",
    "tuned_model_provenance.json",
)
SHARED_DIRS = ("selected_best_params",)

# One file per seed; copied from every per-seed directory.
PER_SEED_GLOBS = (
    "preds_seed*.npz",
    "trace_seed*.parquet",
    "trace_seed*.csv.gz",
    "truth_hashes_seed*.json",
)

# Must be byte-identical in all per-seed directories.
BYTE_IDENTICAL_FILES = ("tuned_model_provenance.json",)

# Assigned per process by the job queue; not part of the condition.
ENV_VOLATILE = ("CUDA_VISIBLE_DEVICES",)


def _read_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"{label}: missing required file: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"{label}: cannot parse {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{label}: expected a JSON object in {path}")
    return value


def _normalised_config(path: Path, expected_seed: int,
                       scenario: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The configuration as stored, and a copy without the top-level seeds for comparison."""
    raw = _read_json(path, label=scenario)
    recorded = raw.get("seeds")
    if recorded != [expected_seed]:
        raise SystemExit(f"{scenario}: {path} records seeds={recorded!r}; expected "
                         f"[{expected_seed}] for this per-seed directory.")
    normalised = copy.deepcopy(raw)
    normalised.pop("seeds", None)
    return raw, normalised


def _environment(path: Path, scenario: str) -> dict[str, Any]:
    env = _read_json(path, label=scenario)
    if not isinstance(env.get("lte_env"), dict):
        raise SystemExit(f"{scenario}: {path} has no object-valued 'lte_env'")
    return env


def _canonical_lte_env(env: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in env["lte_env"].items() if key not in ENV_VOLATILE}


def _first_difference(a: Any, b: Any, path: str = "$") -> str | None:
    """Short description of the first difference between two JSON values."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        a_keys, b_keys = set(a), set(b)
        if a_keys != b_keys:
            return (f"{path}: keys differ; only-left={sorted(a_keys - b_keys)}, "
                    f"only-right={sorted(b_keys - a_keys)}")
        for key in sorted(a_keys):
            diff = _first_difference(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: list lengths {len(a)} != {len(b)}"
        for idx, (left, right) in enumerate(zip(a, b)):
            diff = _first_difference(left, right, f"{path}[{idx}]")
            if diff:
                return diff
        return None
    if a != b:
        return f"{path}: {a!r} != {b!r}"
    return None


def _validate_required_identical_files(shards: list[tuple[int, Path]], scenario: str) -> None:
    ref_seed, ref = shards[0]
    for filename in BYTE_IDENTICAL_FILES:
        ref_path = ref / filename
        if not ref_path.is_file():
            raise SystemExit(f"{scenario}: seed {ref_seed} is missing {filename}")
        expected = ref_path.read_bytes()
        for seed, shard in shards[1:]:
            candidate = shard / filename
            if not candidate.is_file():
                raise SystemExit(f"{scenario}: seed {seed} is missing {filename}")
            if candidate.read_bytes() != expected:
                raise SystemExit(f"{scenario}: {filename} differs between seed {ref_seed} "
                                 f"and seed {seed}; the seeds were not run with the same "
                                 f"selected configurations.")


def merge(prefix: str, scenario: str, seeds: list[int]) -> str:
    """Merge the per-seed directories of one condition."""
    if not seeds:
        raise SystemExit("at least one seed is required")
    if len(seeds) != len(set(seeds)):
        raise SystemExit(f"{scenario}: duplicate requested seeds: {seeds}")

    shards = [(seed, Path(f"{prefix}_{scenario}__s{seed}")) for seed in seeds]
    missing = [str(shard) for _seed, shard in shards if not (shard / "results.csv").is_file()]
    if missing:
        raise SystemExit(f"{scenario}: missing results.csv:\n  " + "\n  ".join(missing))

    ref_seed, ref = shards[0]
    _validate_required_identical_files(shards, scenario)

    ref_config_raw, ref_config_cmp = _normalised_config(ref / "resolved_config.json",
                                                        ref_seed, scenario)
    for seed, shard in shards[1:]:
        _raw, config_cmp = _normalised_config(shard / "resolved_config.json", seed, scenario)
        if config_cmp != ref_config_cmp:
            diff = _first_difference(ref_config_cmp, config_cmp) or "unknown difference"
            raise SystemExit(f"{scenario}: resolved_config.json differs between seed "
                             f"{ref_seed} and seed {seed} beyond the top-level 'seeds'. "
                             f"First difference: {diff}")

    ref_env = _environment(ref / "environment.json", scenario)
    ref_lte_env = _canonical_lte_env(ref_env)
    shard_envs: dict[int, dict[str, Any]] = {ref_seed: ref_env}
    for seed, shard in shards[1:]:
        env = _environment(shard / "environment.json", scenario)
        shard_envs[seed] = env
        lte_env = _canonical_lte_env(env)
        if lte_env != ref_lte_env:
            diff = _first_difference(ref_lte_env, lte_env) or "unknown difference"
            raise SystemExit(f"{scenario}: lte_env in environment.json differs between "
                             f"seed {ref_seed} and seed {seed}. First difference: {diff}")

    # one result row per per-seed directory
    frames: list[pd.DataFrame] = []
    for seed, shard in shards:
        results_path = shard / "results.csv"
        frame = pd.read_csv(results_path)
        if len(frame) != 1:
            raise SystemExit(f"{scenario}: {results_path} has {len(frame)} rows, expected 1")
        if "seed" not in frame.columns or int(frame["seed"].iloc[0]) != seed:
            raise SystemExit(f"{scenario}: {results_path} does not hold seed {seed}")
        frames.append(frame)
    results = pd.concat(frames, ignore_index=True).sort_values("seed").reset_index(drop=True)
    merged_seeds = sorted(int(x) for x in results["seed"])
    if merged_seeds != sorted(seeds):
        raise SystemExit(f"{scenario}: merged seed set {merged_seeds} does not equal "
                         f"requested {sorted(seeds)}")

    out = Path(f"{prefix}_{scenario}")
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "results.csv", index=False)

    # mean and sample standard deviation (ddof=1) across seeds, as in runner.py
    numeric_columns = results.select_dtypes(include=[np.number]).columns.tolist()
    pd.DataFrame({"mean": results[numeric_columns].mean(),
                  "std": results[numeric_columns].std(ddof=1)}).to_csv(out / "summary.csv")

    merged_config = copy.deepcopy(ref_config_raw)
    merged_config["seeds"] = merged_seeds
    (out / "resolved_config.json").write_text(json.dumps(merged_config, indent=2) + "\n")

    # environment.json of the merged directory: all seeds, no single CUDA mask, and the
    # device of every seed
    merged_env = copy.deepcopy(ref_env)
    if isinstance(merged_env.get("cli_args"), dict):
        merged_env["cli_args"]["seeds"] = merged_seeds
        merged_env["cli_args"]["out"] = str(out)
    merged_env["lte_env"].pop("CUDA_VISIBLE_DEVICES", None)
    merged_env["merged_from_shards"] = True
    merged_env["shard_devices"] = {
        str(seed): {"device": shard_envs[seed].get("device"),
                    "CUDA_VISIBLE_DEVICES": shard_envs[seed]["lte_env"].get("CUDA_VISIBLE_DEVICES")}
        for seed in merged_seeds
    }
    (out / "environment.json").write_text(json.dumps(merged_env, indent=2) + "\n")

    for filename in SHARED_FILES:
        src = ref / filename
        if src.is_file():
            shutil.copy2(src, out / filename)
    for dirname in SHARED_DIRS:
        src = ref / dirname
        if src.is_dir():
            shutil.copytree(src, out / dirname, dirs_exist_ok=True)

    for _seed, shard in shards:
        for pattern in PER_SEED_GLOBS:
            for src in shard.glob(pattern):
                destination = out / src.name
                if destination.exists():
                    raise SystemExit(f"{scenario}: {destination} already exists")
                shutil.copy2(src, destination)

    (out / "merged_from_shards.json").write_text(json.dumps({
        "prefix": prefix, "scenario": scenario, "seeds": merged_seeds,
        "shard_dirs": [str(path) for _seed, path in shards],
        "resolved_config_comparison": "identical apart from the top-level seeds",
        "environment_comparison": "lte_env, without " + ", ".join(ENV_VOLATILE),
        "required_byte_identical_files": list(BYTE_IDENTICAL_FILES),
    }, indent=2) + "\n")

    return f"{out}/  <- {len(results)} seeds {merged_seeds}"


def main() -> int:
    parser = argparse.ArgumentParser(description="merge per-seed output directories")
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--scenarios", required=True, help="space-separated condition names")
    parser.add_argument("--seeds", required=True, help="space-separated integer seeds")
    args = parser.parse_args()

    try:
        seeds = [int(value) for value in args.seeds.split()]
    except ValueError as exc:
        raise SystemExit(f"invalid --seeds value: {args.seeds!r}") from exc
    scenarios = args.scenarios.split()
    if not scenarios:
        raise SystemExit("at least one condition is required")

    for scenario in scenarios:
        print("  " + merge(args.prefix, scenario, seeds))
    print(f"\nmerged {len(scenarios)} conditions x {len(seeds)} seeds")
    print("The __s<seed>/ directories are kept; delete them once the tables are built.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
