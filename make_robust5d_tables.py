#!/usr/bin/env python3
"""
make_robust5d_tables.py: build the result tables of the paper from the run outputs.

Inputs
    <prefix>_<condition>/                  merged output directories of the evaluation
                                           under varying conditions (results.csv,
                                           tuned_model_provenance.json, truth hashes)
    <params-dir>/final_test_summary.json   held-out evaluation over seeds 101-110

Outputs (into --out, default paper_tables_<prefix without "robust_">)
    table1_connected_vs_present.tex   Table 1    connected and present UE counts
    table2_main.tex                   Table 2    held-out occupancy-estimation error
    tableS7_arrival.tex               Table S7   arrival profiles
    tableS8_site.tex                  Table S8   joint site profiles
    tableS9_scale.tex                 Table S9   cell scales (NMAE)
    tableS10_service_mix.tex          Table S10  service mixtures
    tableS11_rrc_timer.tex            Table S11  RRC inactivity timers
    tableS12_dwell.tex                Table S12  dwell-time scale and composition
    tableS13_usage_resident_bg.tex    Table S13  usage, resident and background composition
    tableS14_impairments.tex          Table S14  over-the-air observation impairments
    robust5d_long.csv                 one row per (table, condition, estimator, view)
    PROTOCOL.txt                      study prefixes, parameter hashes and seeds of the runs

All statistics over seeds are the mean and the sample standard deviation (ddof=1).
Percentage changes are taken against the default setting for the same seeds and view.

The script stops when a condition is missing, when the conditions do not share the study
prefixes, the parameter files and the seed set, when an impairment condition does not
have the simulated trace of the default setting, or when the held-out summary was made
with other parameter files or another trace length.

    python make_robust5d_tables.py --prefix robust_s3c5_cal \\
        --params-dir tune_out_s3c5 --seeds "101 102 103 104 105"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
MODELS = ("Cell_XGB", "PerUE_XGB", "Hybrid_XGB")            # evaluation under varying conditions
MAIN_MODELS = MODELS + ("Cell_LSTM", "PerUE_LSTM", "Hybrid_LSTM")   # held-out evaluation
PRETTY = {m: m.replace("_", "-") for m in MAIN_MODELS}
MODES = ("A", "B")
VIEW = {"A": "Network-side", "B": "Over-the-air"}

DEFAULT_AB = "main"          # default setting, both views
DEFAULT_B = "main_bonly"     # default setting run in the over-the-air view only; the
                             # impairment conditions are run the same way

# Tables S7-S13. A row is (condition, CSV label, first label line, second label line).
# "axis" is the key of the table in robust5d_long.csv.
AXES: dict[str, dict] = {
    "T5a_arrival": dict(
        file="tableS7_arrival.tex", nmae=False,
        rows=[("main", "Comprehensive (default)", "Comprehensive (default)", ""),
              ("arr_resident", "Residential", "Residential", ""),
              ("arr_office", "Office", "Office", ""),
              ("arr_transport", "Transport", "Transport", "")]),
    "T5b_site": dict(
        file="tableS8_site.tex", nmae=False,
        rows=[("main", "Comprehensive (default)", "Comprehensive (default)", ""),
              ("site_resident", "Residential", "Residential", ""),
              ("site_office", "Office", "Office", ""),
              ("site_transport", "Transport", "Transport", "")]),
    "scale": dict(
        file="tableS9_scale.tex", nmae=True,
        rows=[("scale_tiny", "Tiny", "Tiny", ""),
              ("scale_small", "Small", "Small", ""),
              ("scale_medium", "Medium", "Medium", ""),
              ("main", "Large (default)", "Large (default)", ""),
              ("scale_xlarge", "XLarge", "XLarge", "")]),
    "service_mix": dict(
        file="tableS10_service_mix.tex", nmae=False,
        rows=[("main", "Default (0.20/0.35/0.45)", "Default (0.20/0.35/0.45)", ""),
              ("mix_voice_heavy", "Voice-heavy", "Voice-heavy", ""),
              ("mix_streaming_heavy", "Streaming-heavy", "Streaming-heavy", ""),
              ("mix_browsing_heavy", "Browsing-heavy", "Browsing-heavy", "")]),
    "rrc_timer": dict(
        file="tableS11_rrc_timer.tex", nmae=False,
        rows=[("timer_5", "5 s", "5 s", ""),
              ("main", "10 s (default)", "10 s (default)", ""),
              ("timer_15", "15 s", "15 s", ""),
              ("timer_30", "30 s", "30 s", "")]),
    "dwell": dict(
        file="tableS12_dwell.tex", nmae=False,
        rows=[("dwell_scale_05", "Dwell-time scale: x0.5",
               "Dwell-time scale:", r"\quad $\times$0.5"),
              ("main", "Default", "Default", ""),
              ("dwell_scale_20", "Dwell-time scale: x2.0",
               "Dwell-time scale:", r"\quad $\times$2.0"),
              ("dwellmix_transient_heavy", "Dwell composition: transient-heavy",
               "Dwell composition:", r"\quad transient-heavy"),
              ("dwellmix_stationary_heavy", "Dwell composition: stationary-heavy",
               "Dwell composition:", r"\quad stationary-heavy"),
              ("dwellmix_homogeneous", "Dwell composition: homogeneous",
               "Dwell composition:", r"\quad homogeneous")]),
    "usage_resident_bg": dict(
        file="tableS13_usage_resident_bg.tex", nmae=False,
        rows=[("main", "Default", "Default", ""),
              ("usagemix_low_heavy", "Usage intensity: low-heavy",
               "Usage intensity:", r"\quad low-heavy"),
              ("usagemix_high_heavy", "Usage intensity: high-heavy",
               "Usage intensity:", r"\quad high-heavy"),
              ("usagemix_homogeneous", "Usage intensity: homogeneous",
               "Usage intensity:", r"\quad homogeneous"),
              ("resident_15", "Resident population: 15 UEs",
               "Resident population:", r"\quad 15 UEs"),
              ("resident_60", "Resident population: 60 UEs",
               "Resident population:", r"\quad 60 UEs"),
              ("bg_chatty_heavy", "Background reconnection: chatty-heavy",
               "Background reconnection:", r"\quad chatty-heavy"),
              ("bg_quiet_heavy", "Background reconnection: quiet-heavy",
               "Background reconnection:", r"\quad quiet-heavy")]),
}

# Table S14: four blocks, one impairment parameter varied in each, over-the-air view only.
# A block is (axis key in robust5d_long.csv, first label line, second label line, rows).
NOISE_BLOCKS = [
    ("noise:DRX miss probability", "C-DRX miss probability",
     r"\quad(per connected UE per slot)",
     [("noise_drx_000", "0.00"), (DEFAULT_B, "0.05 (default)"),
      ("noise_drx_010", "0.10"), ("noise_drx_020", "0.20")]),
    ("noise:Release detection delay", "Mean release-detection delay", "",
     [("noise_reldelay_00", "0.0 s"), (DEFAULT_B, "1.5 s (default)"),
      ("noise_reldelay_30", "3.0 s"), ("noise_reldelay_50", "5.0 s")]),
    ("noise:Release false negative", "Aggregate release FN probability", "",
     [("noise_relfn_000", "0.00"), (DEFAULT_B, "0.05 (default)"),
      ("noise_relfn_010", "0.10"), ("noise_relfn_020", "0.20")]),
    ("noise:Release false positive", "Aggregate release FP rate", "",
     [("noise_relfp_0000", "0.000"), ("noise_relfp_0005", "0.005"),
      ("noise_relfp_0010", "0.010"), (DEFAULT_B, "0.020 (default)")]),
]

# Table 1: (condition, label)
CONNECTED_ROWS = [
    ("main", "Default setting"),
    ("timer_5", "RRC inactivity timer 5~s"),
    ("timer_15", "RRC inactivity timer 15~s"),
    ("timer_30", "RRC inactivity timer 30~s"),
    ("bg_quiet_heavy", "Background-reconnection mix: quiet-heavy"),
    ("bg_chatty_heavy", "Background-reconnection mix: chatty-heavy"),
]

PROTOCOL_KEYS = ("study_prefix", "base_study_prefix", "train_ratio",
                 "parameter_hashes", "param_file_sha256")
BS = chr(92)              # one backslash
EOL = " " + BS + BS       # end of a table row


# --------------------------------------------------------------------------------------
def _std(values) -> float:
    """Sample standard deviation across seeds (ddof=1)."""
    v = np.asarray(values, dtype=float)
    return float(v.std(ddof=1)) if len(v) > 1 else 0.0


def _load(prefix: str, name: str):
    d = Path(f"{prefix}_{name}")
    res, prov = d / "results.csv", d / "tuned_model_provenance.json"
    if not res.exists() or not prov.exists():
        return None
    return pd.read_csv(res), json.loads(prov.read_text()), d


def _cell(df: pd.DataFrame, model: str, mode: str, nmae: bool):
    """(mean, sample SD) over seeds of one estimator in one view, or None."""
    col = f"{model}_{mode}" + ("_nmae" if nmae else "")
    if col not in df.columns:
        return None
    v = pd.to_numeric(df[col], errors="coerce").dropna().values
    return (float(v.mean()), _std(v)) if len(v) else None


def _fmt(ms, digits=2) -> str:
    return "--" if ms is None else f"{ms[0]:.{digits}f} $\\pm$ {ms[1]:.{digits}f}"


def _occupancy(df: pd.DataFrame) -> float:
    """Mean over seeds of the mean test-interval occupancy."""
    return float(pd.to_numeric(df["mean_present_test"], errors="coerce").mean())


# --------------------------------------------------------------------------------------
def collect(prefix: str, needed: list[str]):
    """Load every needed condition and check that they come from one set of runs."""
    frames, provs, dirs, seeds, missing = {}, {}, {}, {}, []
    for name in sorted(set(needed)):
        got = _load(prefix, name)
        if got is None:
            missing.append(f"{prefix}_{name}/")
            continue
        frames[name], provs[name], dirs[name] = got
        seeds[name] = tuple(sorted(int(s) for s in frames[name]["seed"]))
    if missing:
        raise SystemExit("Missing conditions:\n  " + "\n  ".join(missing)
                         + "\n\nRun them:  SCENARIOS='<names>' CONFIRM=1 "
                           "bash run_robustness5d_controlled_seeds.sh")

    ref_name = DEFAULT_AB
    ref = {k: provs[ref_name].get(k) for k in PROTOCOL_KEYS}
    for name in sorted(frames):
        cur = {k: provs[name].get(k) for k in PROTOCOL_KEYS}
        diff = {k: (ref[k], cur[k]) for k in PROTOCOL_KEYS if ref[k] != cur[k]}
        if diff:
            lines = [f"    {k}: {ref_name}={a!r}  vs  {name}={b!r}" for k, (a, b) in diff.items()]
            raise SystemExit("The conditions were not run with the same selected "
                             "configurations:\n" + "\n".join(lines))
    uniq = set(seeds.values())
    if len(uniq) > 1:
        lines = [f"    {n:28} seeds={list(s)}" for n, s in sorted(seeds.items())]
        raise SystemExit("The conditions do not share one seed set, so changes against "
                         "the default setting would not be paired:\n" + "\n".join(lines))
    return frames, dirs, {**ref, "seeds": list(next(iter(uniq)))}


def check_seed_set(protocol: dict, requested: list[int]):
    actual = sorted(int(x) for x in protocol["seeds"])
    if sorted(requested) != actual:
        raise SystemExit(f"--seeds {sorted(requested)} does not match the seeds in the "
                         f"results: {actual}.")


def check_impairment_traces(dirs: dict, seeds: list[int]):
    """The impairment conditions change only the observation model, so their simulated
    trace must be the one of the default setting. For every seed the hashes of the
    simulated DataFrame, of the per-UE records and of the per-UE metadata are compared
    with those of the over-the-air default run. A missing hash file is an error."""
    base = dirs[DEFAULT_B]
    noisy = sorted(n for n in dirs if n.startswith("noise_"))
    keys = ("truth_dataframe", "physical_ue_events", "ue_meta")
    bad, missing = [], []
    for seed in seeds:
        ref_p = base / f"truth_hashes_seed{seed}.json"
        if not ref_p.exists():
            missing.append(str(ref_p))
            continue
        ref = json.loads(ref_p.read_text())
        for name in noisy:
            q = dirs[name] / f"truth_hashes_seed{seed}.json"
            if not q.exists():
                missing.append(str(q))
                continue
            cur = json.loads(q.read_text())
            for k in keys:
                if ref.get(k) is None or cur.get(k) is None:
                    missing.append(f"{q}: key {k!r} absent")
                elif ref[k] != cur[k]:
                    bad.append(f"    seed {seed} {name}: {k} {ref[k]} != {cur[k]}")
    if missing:
        raise SystemExit("Trace hashes missing:\n  " + "\n  ".join(missing[:20])
                         + (f"\n  ... and {len(missing) - 20} more" if len(missing) > 20 else ""))
    if bad:
        raise SystemExit("An impairment condition has another simulated trace than the "
                         "default setting:\n" + "\n".join(bad))


# --------------------------------------------------------------------------------------
# Table 1 and Table 2
# --------------------------------------------------------------------------------------
def table1_connected(frames: dict) -> str:
    """Five-day means of the present and connected UE counts over the seeds, and the
    ratio of the two means."""
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             "Condition (one factor changed) & Mean present (UEs) & Mean connected (UEs) "
             "& Connected / present (ratio)" + EOL,
             r"\midrule"]
    for name, label in CONNECTED_ROWS:
        df = frames[name]
        present = float(pd.to_numeric(df["mean_present"]).mean())
        connected = float(pd.to_numeric(df["mean_connected"]).mean())
        lines.append(f"{label} & {present:.1f} & {connected:.1f} & "
                     f"{connected / present:.2f}" + EOL)
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _signed(x: float, digits=2) -> str:
    s = f"{x:+.{digits}f}"
    return "+" + s[1:] if float(s) == 0 else s      # no "-0.00"


def table2_main(params_dir: Path, protocol: dict, default_dir: Path) -> tuple[str, dict]:
    """Held-out error of the six estimators from final_test_summary.json: mean and sample
    SD of the per-seed MAE in each view, and mean and sample SD of the per-seed difference
    network-side minus over-the-air. Returns (LaTeX, meta of the summary)."""
    src = params_dir / "final_test_summary.json"
    if not src.exists():
        raise SystemExit(f"Table 2 needs {src} (stage 3 of run_paper5d_controlled.sh).")
    blob = json.loads(src.read_text())
    results, meta = blob["results"], blob["meta"]

    problems = []
    for key in ("study_prefix", "base_study_prefix"):
        if meta.get(key) != protocol.get(key):
            problems.append(f"    {key}: held-out={meta.get(key)!r}  conditions={protocol.get(key)!r}")
    if abs(float(meta["train_ratio"]) - float(protocol["train_ratio"])) > 1e-9:
        problems.append(f"    train_ratio: held-out={meta['train_ratio']!r}  "
                        f"conditions={protocol['train_ratio']!r}")
    rc = json.loads((default_dir / "resolved_config.json").read_text())
    slots = rc["simulation"]["time"]["total_slots"]
    if meta.get("horizon") is None or int(meta["horizon"]) != int(slots):
        problems.append(f"    horizon: held-out={meta.get('horizon')}  conditions={slots}")
    # every branch that both evaluations use must come from the same parameter file
    h_fp, r_fp = meta["param_file_sha256"], protocol["param_file_sha256"]
    only_r = sorted(set(r_fp) - set(h_fp))
    if only_r:
        problems.append(f"    parameter files used by the conditions only: {only_r}")
    clash = sorted(b for b in set(h_fp) & set(r_fp) if h_fp[b] != r_fp[b])
    if clash:
        problems.append(f"    differing parameter files for {clash}")
    if problems:
        raise SystemExit("The held-out evaluation and the evaluation under varying "
                         "conditions do not match:\n" + "\n".join(problems))

    lines = [r"\begin{tabular}{lccc}", r"\toprule", "Model",
             "& Network-side MAE (UEs)", "& Over-the-air MAE (UEs)",
             "& Difference (UEs)" + EOL, r"\midrule"]
    models = [m for m in MAIN_MODELS if m in results]
    for i, m in enumerate(models):
        a, b, d = results[m]["A"], results[m]["B"], results[m]["paired_A_minus_B"]
        lines += [PRETTY[m],
                  f"& ${a['mean']:.2f} {BS}pm {a['std']:.2f}$",
                  f"& ${b['mean']:.2f} {BS}pm {b['std']:.2f}$",
                  f"& ${_signed(d['mean'])} {BS}pm {d['std']:.2f}$" + EOL]
        if i + 1 < len(models):
            lines.append("")
    lines += [r"\bottomrule", r"\end{tabular}"]
    print(f"  Table 2: {len(models)} estimators, test seeds {meta['test_seeds']}")
    return "\n".join(lines) + "\n", meta


# --------------------------------------------------------------------------------------
# Tables S7-S14
# --------------------------------------------------------------------------------------
def _header(first: str, unit: str) -> list[str]:
    cols = [f"& {BS}shortstack{{{PRETTY[m]}{BS}{BS}{unit}}}" for m in MODELS]
    cols[-1] += EOL
    return [first] + cols


def axis_table(frames: dict, spec: dict) -> str:
    """One of Tables S7-S13: two rows per condition, one per view, with the mean
    test-interval occupancy on the network-side row."""
    nmae = spec["nmae"]
    dg = 3 if nmae else 2
    lines = [r"\begin{tabular}{ll r ccc}", r"\toprule"]
    lines += _header(r"Condition & View & \shortstack{Mean occupancy\\(UEs)}",
                     "NMAE" if nmae else "MAE (UEs)")
    lines += [r"\midrule", ""]
    rows = spec["rows"]
    for i, (name, _label, l1, l2) in enumerate(rows):
        df = frames[name]
        for mode, lab, occ in (("A", l1, f" {_occupancy(df):.1f}"), ("B", l2, "")):
            cells = [f"& {_fmt(_cell(df, m, mode, nmae), dg)}" for m in MODELS]
            cells[-1] += EOL
            lines += [f"{lab} & {VIEW[mode]} &{occ}"] + cells
        lines += [r"\addlinespace", ""] if i + 1 < len(rows) else [""]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def impairment_table(frames: dict) -> str:
    """Table S14: MAE in the over-the-air view under each impairment level."""
    lines = [r"\begin{tabular}{ll ccc}", r"\toprule"]
    lines += _header("Factor & Level", "MAE (UEs)")
    lines += [r"\midrule", ""]
    for j, (_axis, l1, l2, rows) in enumerate(NOISE_BLOCKS):
        for i, (name, level) in enumerate(rows):
            first = l1 if i == 0 else (l2 if i == 1 else "")
            cells = [f"& {_fmt(_cell(frames[name], m, 'B', False))}" for m in MODELS]
            cells[-1] += EOL
            lines += [first, f"& {level}"] + cells
        lines += [r"\addlinespace", ""] if j + 1 < len(NOISE_BLOCKS) else [""]
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def long_rows(frames: dict, axis: str, default: str, nmae: bool, rows, modes) -> list[dict]:
    """Rows of robust5d_long.csv for one table: mean and sample SD of the metric, the
    absolute change and the percentage change of the mean against the default setting."""
    base_df = frames[default]
    out = []
    for name, label in rows:
        df = frames[name]
        for m in MODELS:
            for mode in modes:
                cur, base = _cell(df, m, mode, nmae), _cell(base_df, m, mode, nmae)
                if cur is None:
                    continue
                d_abs = cur[0] - base[0] if base else np.nan
                d_rel = 100.0 * (cur[0] / base[0] - 1.0) if base and base[0] > 0 else np.nan
                out.append(dict(
                    axis=axis, scenario=name, label=label, model=m, mode=mode,
                    n_seeds=int(len(df)), mean_present=round(_occupancy(df), 2),
                    metric="NMAE" if nmae else "MAE",
                    value_mean=round(cur[0], 6), value_std=round(cur[1], 6),
                    delta_vs_anchor=round(d_abs, 6) if np.isfinite(d_abs) else "",
                    rel_degradation_pct=round(d_rel, 2) if np.isfinite(d_rel) else ""))
    return out


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="build the result tables of the paper")
    ap.add_argument("--prefix", default="robust_s3c5_cal",
                    help="prefix of the merged condition directories (<prefix>_main, ...)")
    ap.add_argument("--params-dir", default="tune_out_s3c5",
                    help="directory with final_test_summary.json")
    ap.add_argument("--seeds", default="101 102 103 104 105",
                    help="seeds of the evaluation under varying conditions")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name = Path(args.prefix).name
    out = Path(args.out or f"paper_tables_{name.replace('robust_', '')}")
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split()]

    needed = [DEFAULT_AB, DEFAULT_B] + [n for n, _ in CONNECTED_ROWS]
    for spec in AXES.values():
        needed += [r[0] for r in spec["rows"]]
    for _a, _l1, _l2, rows in NOISE_BLOCKS:
        needed += [n for n, _ in rows]

    frames, dirs, protocol = collect(args.prefix, needed)
    check_seed_set(protocol, seeds)
    check_impairment_traces(dirs, seeds)

    t2, main_meta = table2_main(Path(args.params_dir), protocol, dirs[DEFAULT_AB])
    (out / "table2_main.tex").write_text(t2)
    (out / "table1_connected_vs_present.tex").write_text(table1_connected(frames))

    rows: list[dict] = []
    for axis, spec in AXES.items():
        (out / spec["file"]).write_text(axis_table(frames, spec))
        rows += long_rows(frames, axis, DEFAULT_AB, spec["nmae"],
                          [(r[0], r[1]) for r in spec["rows"]], MODES)
    (out / "tableS14_impairments.tex").write_text(impairment_table(frames))
    for axis, _l1, _l2, blk in NOISE_BLOCKS:
        rows += long_rows(frames, axis, DEFAULT_B, False, blk, ("B",))
    pd.DataFrame(rows).to_csv(out / "robust5d_long.csv", index=False)

    (out / "PROTOCOL.txt").write_text(
        "\n".join(f"{k}: {protocol[k]}" for k in PROTOCOL_KEYS)
        + f"\nconditions: {len(frames)}\n"
        + f"condition_seeds: {protocol['seeds']}\n"
        + f"condition_estimators: {list(MODELS)}\n"
        + f"heldout_seeds: {main_meta['test_seeds']}\n"
        + f"heldout_estimators: {[m for m in MAIN_MODELS]}\n"
        + f"recorded_slots: {main_meta['horizon']}\n")

    print(f"wrote {len(list(out.glob('*.tex')))} LaTeX tables, robust5d_long.csv "
          f"({len(rows)} rows) and PROTOCOL.txt -> {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
