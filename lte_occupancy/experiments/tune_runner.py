"""
experiments/tune_runner.py: hyperparameter search and held-out evaluation.

Hyperparameter search
    One Optuna study per branch or fusion stage, with a seeded multivariate TPE sampler.
    The traces of the development seeds are split 60/20/20 and the objective is the
    validation MAE averaged over the development seeds and both observation views, so the
    two views share one configuration. The four cell-level and per-UE branches are
    searched first. Their selected configurations are then held fixed while the fusion
    stage is searched on the cell-level and calibrated per-UE estimates; fusion_mode
    (direct, residual or gated) is one of its hyperparameters.

Held-out evaluation
    For every test seed all estimators are fitted on the first 80% of the trace and
    evaluated on the last 20%. The summary holds, per estimator and view, the per-seed
    MAE, its mean, sample standard deviation and the Student-t 95% confidence interval of
    the mean, and the per-seed difference network-side minus over-the-air.

Several worker processes can add trials to one study through a shared journal file. The
order in which their trials finish is not fixed, so a repeated search does not reproduce
the trial sequence. Each worker writes its sampler seed, the library versions and the
device to run_meta_*.json.

Examples
  # one of four workers of a branch study (12 trials each, 48 in total)
  python -m lte_occupancy.experiments.tune_runner --branch cell_xgb --trials 12 \\
      --dev-seeds 7 13 42 --horizon 432000 --storage journal:tune_s3c5.journal \\
      --study-prefix s3c5 --out tune_out_s3c5 --worker-index 0 --workers 4
  # fusion stage: reads the s3c5 branch configurations, writes the s3c5_cal studies
  python -m lte_occupancy.experiments.tune_runner --branch hybrid_xgb --trials 12 \\
      --dev-seeds 7 13 42 --horizon 432000 --storage journal:tune_s3c5_cal.journal \\
      --study-prefix s3c5_cal --base-study-prefix s3c5 --out tune_out_s3c5
  # held-out evaluation of one seed, then the merge of all per-seed files
  python -m lte_occupancy.experiments.tune_runner --final --test-seeds 101 --out-tag 101 \\
      --horizon 432000 --study-prefix s3c5_cal --base-study-prefix s3c5 --out tune_out_s3c5
  python -m lte_occupancy.experiments.tune_runner --final --merge-shards \\
      --study-prefix s3c5_cal --base-study-prefix s3c5 --out tune_out_s3c5
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error

from . import tuning as TU
from ..estimation import fusion as FU

MODES = TU.MODES
HYBRID_FAMILY = {"hybrid_xgb": "xgb", "hybrid_lstm": "lstm"}
MODEL_ORDER = ("Cell_XGB", "PerUE_XGB", "Hybrid_XGB", "Cell_LSTM", "PerUE_LSTM", "Hybrid_LSTM")
SUMMARY = "final_test_summary"


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _atomic_write_json(path: Path, obj) -> None:
    """Write through a temporary file and os.replace, so that concurrent workers never
    leave a half-written file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)


def _std(values) -> float:
    """Sample standard deviation across seeds (ddof=1); zero for a single seed."""
    v = np.asarray(values, dtype=float)
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def _ci95(values):
    """Two-sided Student-t 95% confidence interval of the mean, df = n - 1."""
    from scipy.stats import t as student_t
    v = np.asarray(values, dtype=float)
    half = float(student_t.ppf(0.975, df=len(v) - 1)) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - half), float(v.mean() + half)]


def _file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_datasets(seeds, horizon, modes, ratios=(0.6, 0.2, 0.2)):
    return [TU.build_dataset(seed=s, modes=modes, horizon=horizon, ratios=ratios) for s in seeds]


# --------------------------------------------------------------------------------------
# selection objectives
# --------------------------------------------------------------------------------------
def obj_base(trial, datasets, modes, branch, device):
    """Cell-level or per-UE branch."""
    return TU.objective_base(trial, datasets, modes, branch, device)


def obj_hybrid_xgb(trial, bp_cache, modes):
    """Fusion stage of the XGB family: validation MAE of the hybrid estimate, averaged
    over the development seeds and the views."""
    params = FU.sample_hybrid_xgb(trial)
    fusion_mode = trial.suggest_categorical("fusion_mode", list(FU.FUSION_MODES))
    maes = []
    for per_mode in bp_cache:
        for mode in modes:
            bp = per_mode[mode]
            te, ve, b1 = bp["train_end"], bp["val_end"], bp["b1"]
            Ztr, ytr = bp["Z_oof"][b1:te], bp["y"][b1:te]
            cell_tr, perue_tr = bp["oof_cell"][b1:te], bp["oof_perue"][b1:te]
            sl = slice(te, ve)
            mdl = FU.fit_hybrid_xgb(Ztr, ytr, cell_tr, perue_tr, params, 0, fusion_mode)
            pred = FU.predict_hybrid_xgb(mdl, bp["Z_full"][sl], bp["full_cell"][sl],
                                         bp["full_perue"][sl])
            maes.append(mean_absolute_error(bp["y"][sl], pred))
    return float(np.mean(maes))


def obj_hybrid_lstm(trial, bp_cache, modes, device):
    """Fusion stage of the LSTM family. Training sequences come from the OOF region
    [b1, train_end) and stay inside one fold; the MAE is taken over the validation slots."""
    hp = FU.sample_hybrid_lstm(trial)
    fusion_mode = trial.suggest_categorical("fusion_mode", list(FU.FUSION_MODES))
    maes = []
    for per_mode in bp_cache:
        for mode in modes:
            bp = per_mode[mode]
            te, ve, b1 = bp["train_end"], bp["val_end"], bp["b1"]
            _full, mae = FU.train_lstm_regressor(
                Z_train=bp["Z_oof"], y_train=bp["y"], train_idx=range(b1, te),
                Z_eval=bp["Z_full"], y_eval=bp["y"], eval_idx=range(te, ve),
                device=device, train_forbid_boundaries=FU._fold_bounds(te, TU.N_FOLDS),
                eval_forbid_boundaries=(), fusion_mode=fusion_mode,
                base_cell_train=bp["oof_cell"], base_perue_train=bp["oof_perue"],
                base_cell_eval=bp["full_cell"], base_perue_eval=bp["full_perue"],
                **FU._lstm_reg_kwargs(hp))
            maes.append(mae)
    return float(np.mean(maes))


# --------------------------------------------------------------------------------------
# studies
# --------------------------------------------------------------------------------------
def _make_storage(spec):
    """"journal:<path>" opens an Optuna journal file that several workers can share. Any
    other string is passed to Optuna unchanged."""
    if spec and spec.startswith("journal:"):
        import optuna
        from optuna.storages.journal import JournalFileBackend
        return optuna.storages.JournalStorage(JournalFileBackend(spec[len("journal:"):]))
    return spec


def _make_sampler(seed: int):
    """Seeded multivariate TPE sampler."""
    import optuna
    return optuna.samplers.TPESampler(seed=seed, multivariate=True)


def _effective_seed(args) -> int:
    """Sampler seed of this worker: base seed plus worker index, so that the workers of a
    study do not propose the same initial trials."""
    return int(args.sampler_seed) + int(args.worker_index)


def _versions(device) -> dict:
    import optuna
    torch_ver, cuda_ok = None, None
    try:
        import torch
        torch_ver, cuda_ok = torch.__version__, bool(torch.cuda.is_available())
    except Exception:
        pass
    return {"optuna_version": optuna.__version__, "torch_version": torch_ver,
            "cuda_available": cuda_ok, "device": device}


def _write_run_meta(out: Path, args, device, kind: str):
    """Record of one worker process: run_meta_<prefix>_<kind>_w<worker>.json."""
    wi = int(args.worker_index)
    meta = {"kind": kind, "modes": list(args.modes), "horizon": args.horizon,
            "study_prefix": args.study_prefix,
            "base_study_prefix": args.base_study_prefix or args.study_prefix}
    if kind == "final":
        meta.update({"test_seeds": list(args.test_seeds), "families": list(args.families)})
    else:
        meta.update({"dev_seeds": list(args.dev_seeds), "trials": args.trials,
                     "sampler": "TPESampler(multivariate=True)",
                     "sampler_seed_base": int(args.sampler_seed), "worker_index": wi,
                     "sampler_seed_effective": _effective_seed(args),
                     "workers": args.workers})
    meta.update(_versions(device))
    _atomic_write_json(out / f"run_meta_{args.study_prefix}_{kind}_w{wi}.json", meta)


def _save_best(out, name, study):
    # best_value_val_or_oracle holds the validation objective; the key name is kept
    # because the archived parameter files, whose SHA-256 the run records list, use it.
    best = {"study": name, "n_trials": len(study.trials),
            "best_value_val_or_oracle": study.best_value, "params": study.best_params}
    _atomic_write_json(out / f"best_{name}.json", best)
    print(f"[{name}] best={study.best_value:.4f}  params={study.best_params}")


def _hybrid_cache(out, datasets, modes, args, family, device):
    """Branch estimates and fusion vectors of every development dataset and view, computed
    once with the selected branch configurations and used by all trials of a fusion-stage
    study."""
    _FAM, cell_branch, perue_branch, _hyb = TU.FAMILIES[family]
    cell_p = TU.load_params(out, args.study_prefix, args.base_study_prefix, cell_branch)
    perue_p = TU.load_params(out, args.study_prefix, args.base_study_prefix, perue_branch)
    return [{m: TU.base_preds_for(ds, m, family, cell_p, perue_p, device) for m in modes}
            for ds in datasets]


def run_study(args, device):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = _make_storage(args.storage)
    modes = MODES                      # the search always covers both views
    args.modes = list(modes)
    datasets = build_datasets(args.dev_seeds, args.horizon, modes)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    _write_run_meta(out, args, device, kind=args.branch)

    if args.branch in TU.BASE_BRANCHES:
        def objective(t):
            return obj_base(t, datasets, modes, args.branch, device)
    else:
        bp_cache = _hybrid_cache(out, datasets, modes, args, HYBRID_FAMILY[args.branch], device)
        if args.branch == "hybrid_xgb":
            def objective(t):
                return obj_hybrid_xgb(t, bp_cache, modes)
        else:
            def objective(t):
                return obj_hybrid_lstm(t, bp_cache, modes, device)

    name = f"{args.study_prefix}_{args.branch}_{TU.STUDY_TAG}"
    study = optuna.create_study(direction="minimize", study_name=name, storage=storage,
                                sampler=_make_sampler(_effective_seed(args)),
                                load_if_exists=True)
    study.optimize(objective, n_trials=args.trials)
    _save_best(out, name, study)


# --------------------------------------------------------------------------------------
# held-out evaluation
# --------------------------------------------------------------------------------------
def _shard_path(out: Path, tag) -> Path:
    """Per-seed files sit next to the merged summary: final_test_summary.shard_<tag>.json."""
    return out / (f"{SUMMARY}.shard_{tag}.json" if tag else f"{SUMMARY}.json")


def _param_shas(out: Path, args, families) -> dict:
    """SHA-256 of the parameter file of every branch the evaluation loads."""
    shas = {}
    for fam in families:
        for br in TU.FAMILIES[fam][1:]:
            shas[br] = _file_sha256(TU.param_path(out, args.study_prefix,
                                                  args.base_study_prefix, br))
    return shas


def final_eval(args, device):
    """Fit and evaluate all estimators of the requested families for every test seed."""
    out = Path(args.out)
    modes = tuple(args.modes)
    families = tuple(args.families)
    _write_run_meta(out, args, device, kind="final")
    params = {br: TU.load_params(out, args.study_prefix, args.base_study_prefix, br)
              for fam in families for br in TU.FAMILIES[fam][1:]}
    # selection is finished: 80% training, 20% test, no validation part
    datasets = build_datasets(args.test_seeds, args.horizon, modes, ratios=(0.8, 0.0, 0.2))
    rows = {}            # model -> view -> {seed: test MAE}
    occupancy = {}       # seed -> mean occupancy over the test interval

    def add(model, mode, seed, val):
        if val is None or not np.isfinite(val):
            return
        rows.setdefault(model, {a: {} for a in MODES})[mode][int(seed)] = float(val)

    for ds in datasets:
        y, T, te = ds["y"], ds["T"], ds["train_end"]
        te_sl = slice(ds["val_end"], T)
        seed = ds["seed"]
        # The occupancy counts are integers, so their float64 sum is exact and the mean
        # is the same on every machine.
        occupancy[int(seed)] = float(np.mean(y[te_sl], dtype=np.float64))
        for m in modes:
            for fam in families:
                FAM, cell_branch, perue_branch, hyb_branch = TU.FAMILIES[fam]
                bp = TU.base_preds_for(ds, m, fam, params[cell_branch], params[perue_branch],
                                       device)
                add(f"Cell_{FAM}", m, seed, TU.interval_mae(y, bp["full_cell"], te_sl))
                add(f"PerUE_{FAM}", m, seed, TU.interval_mae(y, bp["full_perue"], te_sl))
                pred = np.asarray(TU.fit_predict_hybrid(bp, params[hyb_branch], fam, te_sl,
                                                        device, seed), dtype=np.float64)
                fm = np.isfinite(pred)
                if not fm.any():
                    raise RuntimeError(
                        f"Hybrid_{FAM} produced no finite test prediction (view {m}, seed "
                        f"{seed}); check seq_len against the length of the test interval.")
                add(f"Hybrid_{FAM}", m, seed,
                    mean_absolute_error(np.asarray(y[te_sl])[fm], pred[fm]))

    _report(rows, occupancy, out, args, _param_shas(out, args, families))


def _report(rows, occupancy, out, args, shas):
    """Write the summary of the seeds in rows (one per-seed file when --out-tag is given)."""
    tag = args.out_tag
    if not tag:
        print("\n=== held-out test MAE (UEs): mean +/- sample SD over seeds ===")
    summary = {}
    for model in [m for m in MODEL_ORDER if m in rows]:
        line, txt = {}, []
        for m in MODES:
            d = rows[model][m]
            if not d:
                continue
            ks = sorted(d)
            v = np.array([d[k] for k in ks], float)
            line[m] = {"mean": float(v.mean()), "std": _std(v), "n_seeds": len(v),
                       "per_seed": {str(k): float(x) for k, x in zip(ks, v)}}
            if len(v) > 1:
                line[m]["ci95"] = _ci95(v)
            txt.append(f"{m}={v.mean():.3f}+/-{_std(v):.3f}")
        # network-side minus over-the-air, paired on the seed
        shared = sorted(set(rows[model]["A"]) & set(rows[model]["B"]))
        if len(shared) > 1:
            d = (np.array([rows[model]["A"][s] for s in shared], float)
                 - np.array([rows[model]["B"][s] for s in shared], float))
            line["paired_A_minus_B"] = {"mean": float(d.mean()), "std": _std(d),
                                        "n_seeds": len(d)}
            txt.append(f"  A-B={d.mean():+.3f}+/-{_std(d):.3f}")
        summary[model] = line
        if not tag:
            print(f"  {model:12} " + "  ".join(txt))
    seeds = sorted(occupancy)
    occ = np.array([occupancy[s] for s in seeds], float)
    meta = {"study_prefix": args.study_prefix,
            "base_study_prefix": args.base_study_prefix or args.study_prefix,
            "test_seeds": seeds, "horizon": args.horizon, "train_ratio": 0.8,
            "std_ddof": 1, "ci95": "Student-t interval of the mean, df = n - 1",
            "shard_tag": tag, "param_file_sha256": shas}
    path = _shard_path(out, tag)
    _atomic_write_json(path, {
        "meta": meta,
        "mean_present_test": {"mean": float(occ.mean()),
                              "per_seed": {str(s): float(x) for s, x in zip(seeds, occ)}},
        "results": summary})
    print(f"\nsaved -> {path}")


def merge_shards(args):
    """Combine the per-seed files of --out into final_test_summary.json. The statistics
    are computed again from the stored per-seed values; no model is run."""
    out = Path(args.out)
    shards = sorted(out.glob(f"{SUMMARY}.shard_*.json"))
    if not shards:
        raise SystemExit(f"No {out}/{SUMMARY}.shard_*.json. Run the per-seed evaluations "
                         f"first (--final --out-tag <TAG>).")
    rows, occupancy, metas = {}, {}, []
    for sp in shards:
        blob = json.loads(sp.read_text())
        metas.append(blob["meta"])
        for s, val in blob["mean_present_test"]["per_seed"].items():
            if int(s) in occupancy:
                raise SystemExit(f"Seed {s} appears in more than one per-seed file; they "
                                 f"must cover disjoint seeds.")
            occupancy[int(s)] = float(val)
        for model, per_mode in blob["results"].items():
            for mode in MODES:
                for s, val in (per_mode.get(mode) or {}).get("per_seed", {}).items():
                    rows.setdefault(model, {a: {} for a in MODES})[mode][int(s)] = float(val)
    # all per-seed files must describe one experiment
    for k in ("study_prefix", "base_study_prefix", "horizon", "train_ratio",
              "param_file_sha256"):
        vals = {json.dumps(m.get(k), sort_keys=True) for m in metas}
        if len(vals) > 1:
            raise SystemExit(f"Per-seed files disagree on {k}: {sorted(vals)}.")
    ref = metas[0]
    if (ref["study_prefix"] != args.study_prefix
            or ref["base_study_prefix"] != (args.base_study_prefix or args.study_prefix)):
        raise SystemExit("The per-seed files were written under other study prefixes than "
                         "the ones given here.")
    args.out_tag = None
    args.horizon = ref["horizon"]
    print(f"merging {len(shards)} per-seed files: " + ", ".join(p.name for p in shards))
    _report(rows, occupancy, out, args, ref["param_file_sha256"])


# --------------------------------------------------------------------------------------
def get_device():
    try:
        import torch
        if torch.cuda.is_available():
            return f"cuda:{int(os.environ.get('LTE_GPU_INDEX', 0))}"
    except Exception:
        pass
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description="hyperparameter search and held-out evaluation")
    ap.add_argument("--branch", choices=list(TU.BASE_BRANCHES + TU.HYBRID_BRANCHES),
                    help="run the study of this branch or fusion stage")
    ap.add_argument("--final", action="store_true", help="run the held-out evaluation")
    ap.add_argument("--families", nargs="+", default=["xgb", "lstm"], choices=["xgb", "lstm"],
                    help="with --final: estimator families to evaluate")
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=list(MODES),
                    help="with --final: observation views (A network-side, B over-the-air)")
    ap.add_argument("--out-tag", default=None,
                    help="with --final: write final_test_summary.shard_<TAG>.json, so that "
                         "disjoint seed subsets can run as separate processes")
    ap.add_argument("--merge-shards", action="store_true",
                    help="with --final: merge the per-seed files of --out")
    ap.add_argument("--dev-seeds", nargs="+", type=int, default=[7, 13, 42])
    ap.add_argument("--test-seeds", nargs="+", type=int, default=list(range(101, 111)))
    ap.add_argument("--trials", type=int, default=48, help="trials this worker adds")
    ap.add_argument("--horizon", type=int, default=None,
                    help="recorded slots (default: the configured five days)")
    ap.add_argument("--storage", default=None, help="Optuna storage, e.g. journal:tune_s3c5.journal")
    ap.add_argument("--study-prefix", default="s3c5",
                    help="prefix of the studies of this run and of the fusion-stage "
                         "parameter files")
    ap.add_argument("--base-study-prefix", default=None,
                    help="prefix of the cell-level and per-UE parameter files when it "
                         "differs from --study-prefix")
    ap.add_argument("--sampler-seed", type=int, default=42, help="base TPE sampler seed")
    ap.add_argument("--worker-index", type=int, default=0,
                    help="added to the sampler seed; one index per worker of a study")
    ap.add_argument("--workers", type=int, default=1, help="number of workers (recorded only)")
    ap.add_argument("--out", default="tune_out")
    args = ap.parse_args()
    device = get_device()
    if args.final and args.merge_shards:
        merge_shards(args)
    elif args.final:
        print(f"device={device} held-out evaluation, seeds {args.test_seeds}")
        final_eval(args, device)
    else:
        if not args.branch:
            ap.error("--branch is required unless --final is given")
        print(f"device={device} study {args.study_prefix}_{args.branch}_{TU.STUDY_TAG} "
              f"sampler_seed={args.sampler_seed}+{args.worker_index}={_effective_seed(args)}")
        run_study(args, device)


if __name__ == "__main__":
    main()
