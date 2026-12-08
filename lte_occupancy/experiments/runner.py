"""
experiments/runner.py: command-line entry point of the evaluation under varying conditions.

    python -m lte_occupancy.experiments.runner --params-dir tune_out_s3c5 \\
        --study-prefix s3c5_cal --base-study-prefix s3c5 --families xgb \\
        --seeds 101 102 103 104 105 --timer 10 --out robust_s3c5_cal_main

The condition is selected through environment variables (see config/defaults.py) and the
--timer option. The compute device of the LSTM models follows CUDA_VISIBLE_DEVICES and
LTE_GPU_INDEX. The options are folded into the configuration before anything is written,
so the saved files describe what ran. Every output directory gets:

    results.csv, summary.csv         per-seed errors, their mean and sample SD
    resolved_config.json             the complete configuration of the run
    parameter_registry.csv           the same values with units and sources
    environment.json                 library versions, options, LTE_* variables and the
                                     SHA-256 of the empirical idle-gap file
    tuned_model_provenance.json      selected configurations and SHA-256 of their files
    selected_best_params/            copies of those files
    truth_hashes_seed<seed>.json     hashes of the simulated trace and per-UE records
    feature_manifest_<view>.json     input columns of the cell-level models
    preds_seed<seed>.npz             per-slot estimates
    trace_seed<seed>.parquet         simulated counts (csv.gz when parquet is unavailable)

The run exits with an error when a seed fails, so an incomplete run does not produce a
results table that looks complete.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..config.defaults import build_config
from ..config.registry import write_registry_csv
from .training_tuned import run_one_seed_tuned


def _git_commit() -> str:
    try:
        root = Path(__file__).resolve().parent.parent.parent
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "xgboost", "sklearn", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "not-installed"
    return out


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot(out_dir: Path, cfg, args, device_str: str, use_cuda: bool):
    emp_path = cfg.simulation.background.empirical_idle_gap_file
    env_keys = [k for k in os.environ if k.startswith("LTE_")] + ["CUDA_VISIBLE_DEVICES"]
    (out_dir / "environment.json").write_text(json.dumps({
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "git_commit": _git_commit(),
        "device": device_str,
        "cuda_available": use_cuda,
        "versions": _versions(),
        "cli_args": vars(args),
        "empirical_idle_gap_file": Path(emp_path).name,
        "empirical_idle_gap_sha256": _sha256(emp_path),
        "lte_env": {k: os.environ.get(k) for k in env_keys if k in os.environ},
    }, indent=2))
    (out_dir / "resolved_config.json").write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2, default=str))
    write_registry_csv(cfg=cfg, path=str(out_dir / "parameter_registry.csv"))


def _save_tuned_provenance(out_dir: Path, extras: dict):
    """Which selected configurations the run used: hashes of the parameter dicts, SHA-256
    of the files, and copies of the files."""
    prov = {k: extras[k] for k in ("params_dir", "study_prefix", "base_study_prefix",
                                   "train_ratio", "parameter_hashes", "param_file_sha256",
                                   "selected_params")}
    (out_dir / "tuned_model_provenance.json").write_text(json.dumps(prov, indent=2))
    dst = out_dir / "selected_best_params"
    dst.mkdir(exist_ok=True)
    for src in extras["param_files"].values():
        shutil.copy2(src, dst / Path(src).name)


def _warn_if_development_seeds(args):
    """Warn when an evaluation seed is one of the development seeds, which the search
    recorded in run_meta_*.json. The hyperparameters were selected on those traces, so
    the reported evaluations use seeds disjoint from them."""
    dev = set()
    prefixes = {args.study_prefix, args.base_study_prefix or args.study_prefix}
    for pre in prefixes:
        for p in sorted(Path(args.params_dir).glob(f"run_meta_{pre}_*.json")):
            try:
                dev |= {int(s) for s in (json.loads(p.read_text()).get("dev_seeds") or [])}
            except Exception:
                continue
    overlap = sorted(set(int(s) for s in args.seeds) & dev)
    if overlap:
        print("!" * 72)
        print(f"WARNING: seeds {overlap} are development seeds of the hyperparameter search.")
        print("  The selected configurations were chosen on these traces.")
        print("!" * 72)


def parse_args(defaults):
    p = argparse.ArgumentParser(description="evaluation under varying conditions")
    p.add_argument("--seeds", type=int, nargs="+", default=list(defaults.seeds))
    p.add_argument("--modes", type=str, nargs="+", default=list(defaults.modes),
                   choices=["A", "B"], help="A = network-side view, B = over-the-air view")
    p.add_argument("--timer", type=int, default=int(defaults.simulation.rrc.inactivity_timer_s),
                   help="RRC inactivity timer in seconds")
    p.add_argument("--out", type=str, default="results")
    p.add_argument("--params-dir", type=str, required=True,
                   help="directory with the best_*.json files of the hyperparameter search")
    p.add_argument("--study-prefix", type=str, default="s3c5_cal",
                   help="study prefix of the fusion-stage parameter files")
    p.add_argument("--base-study-prefix", type=str, default="s3c5",
                   help="study prefix of the cell-level and per-UE parameter files")
    p.add_argument("--train-ratio", type=float, default=0.8,
                   help="fraction of the trace used for training; the rest is the test interval")
    p.add_argument("--families", type=str, nargs="+", default=["xgb", "lstm"],
                   choices=["xgb", "lstm"],
                   help="estimator families to fit. The reported evaluation under varying "
                        "conditions uses '--families xgb' (Cell-XGB, PerUE-XGB, Hybrid-XGB).")
    p.add_argument("--overwrite", action="store_true",
                   help="replace a non-empty output directory (default: refuse)")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def _effective_config(cfg, args):
    """The configuration with the command-line options folded in."""
    eff_sim = replace(cfg.simulation,
                      rrc=replace(cfg.simulation.rrc, inactivity_timer_s=float(args.timer)))
    return replace(cfg, seeds=tuple(args.seeds), modes=tuple(args.modes), simulation=eff_sim)


def main():
    import warnings
    # build_cell_features inserts its columns one by one, which makes pandas warn about a
    # fragmented frame on every insert. The inputs are not affected.
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
    base_cfg = build_config()
    args = parse_args(base_cfg)
    if not 0.0 < args.train_ratio < 1.0:
        raise SystemExit("--train-ratio must be strictly between 0 and 1.")
    cfg = _effective_config(base_cfg, args)
    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out_dir} is not empty; use --overwrite to replace it.")
    if args.overwrite and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from ..config.device import DEVICE, USE_CUDA
    device_str = str(DEVICE)
    _warn_if_development_seeds(args)

    print("=" * 64)
    print("LTE cell occupancy estimation: evaluation under varying conditions")
    print("=" * 64)
    print(f"Device: {device_str} (CUDA={USE_CUDA}) | seeds={args.seeds} | "
          f"modes={args.modes} | families={args.families} | RRC timer={args.timer}s | "
          f"condition={cfg.name} | out={out_dir} | params={args.params_dir} "
          f"({args.base_study_prefix}, {args.study_prefix}) | train_ratio={args.train_ratio}")
    print("=" * 64)

    _snapshot(out_dir, cfg, args, device_str, USE_CUDA)

    all_results = []
    failures = []
    shared_saved = False
    t_total = time.time()
    for seed in args.seeds:
        try:
            res, preds, extras = run_one_seed_tuned(
                seed=seed, timer=args.timer, modes=args.modes, cfg=cfg, device=DEVICE,
                params_dir=args.params_dir, study_prefix=args.study_prefix,
                train_ratio=args.train_ratio, base_study_prefix=args.base_study_prefix,
                families=args.families, verbose=not args.quiet)
            all_results.append(res)
            pd.DataFrame(all_results).to_csv(out_dir / "results.csv", index=False)
            to_save = {k: v for k, v in preds.items() if isinstance(v, np.ndarray)}
            to_save["split_idx"] = np.array(preds["split_idx"])
            np.savez(out_dir / f"preds_seed{seed}.npz", **to_save)
            trace = extras["trace"]
            try:
                trace.to_parquet(out_dir / f"trace_seed{seed}.parquet", index=False)
            except Exception:
                trace.to_csv(out_dir / f"trace_seed{seed}.csv.gz", index=False)
            (out_dir / f"truth_hashes_seed{seed}.json").write_text(
                json.dumps(extras["truth_hashes"], indent=2))
            if not shared_saved:          # the same for every seed of the run
                for m, man in extras["manifests"].items():
                    (out_dir / f"feature_manifest_{m}.json").write_text(json.dumps(man, indent=2))
                _save_tuned_provenance(out_dir, extras)
                shared_saved = True
        except Exception as exc:
            print(f"!!! Seed {seed} failed: {exc}")
            import traceback; traceback.print_exc()
            failures.append((seed, repr(exc)))

    df_res = pd.DataFrame(all_results)
    if not df_res.empty:
        df_res.to_csv(out_dir / "results.csv", index=False)
        numeric_cols = df_res.select_dtypes(include=[np.number]).columns.tolist()
        summary = pd.DataFrame({"mean": df_res[numeric_cols].mean(),
                                "std": df_res[numeric_cols].std()})
        summary.to_csv(out_dir / "summary.csv")
        print("\n" + "=" * 64)
        print(f"DONE in {(time.time()-t_total)/60:.1f} min")
        print(summary.round(3).to_string())
        print(f"Saved to: {out_dir}/")

    if failures:
        raise SystemExit(f"{len(failures)} seed(s) failed: {failures}")
    if len(all_results) != len(args.seeds):
        raise SystemExit(f"Incomplete: {len(all_results)}/{len(args.seeds)} seeds produced results.")


if __name__ == "__main__":
    main()
