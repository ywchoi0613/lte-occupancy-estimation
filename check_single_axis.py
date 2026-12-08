#!/usr/bin/env python3
"""
check_single_axis.py: check that every condition of the evaluation under varying
conditions differs from the default setting in its own factor only.

The comparison uses the resolved_config.json that each run wrote. One factor usually
changes several configuration values at once:

    LTE_BG_MIX          three background-reconnection class proportions
    LTE_DWELL_MIX       three dwell-class proportions
    LTE_DWELL_SCALE     three mean dwell-time parameters
    LTE_SERVICE_MIX     the mixture name and the service proportions
    LTE_SCALE_PROFILE   scale name, resident UEs, initial non-resident UEs
    LTE_N_RESIDENTS     resident UEs, initial non-resident UEs

so the changed values are grouped by factor before they are compared with the factor each
condition is meant to change. The base arrival rate follows from the target population,
the resident count and the dwell-time distribution and is not a factor of its own; the
condition name and the seed and view lists are properties of the run.

A joint site profile changes the arrival profile, the dwell-class proportions and the
service mixture together, and the office profile also the usage-class proportions. The
impairment conditions and main_bonly are run in the over-the-air view only, so the
impairment conditions are compared with main_bonly.

    python check_single_axis.py --prefix robust_s3c5_cal
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

# pattern of a flattened configuration path -> factor. The first match wins.
FACTORS = [
    (r"\.arrival\.base_rate$",                     None),          # derived
    (r"^modes$",                                   None),          # run property
    (r"^seeds$",                                   None),          # run property
    (r"^name$",                                    None),          # built from profile and scale
    (r"^scale_profile$",                           "scale"),
    (r"\.arrival\.profile$",                       "arrival_profile"),
    (r"\.mobility\.dwell_classes\..*\.weight$",    "dwell_mix"),
    (r"\.mobility\.dwell_classes\..*mean_dwell$",  "dwell_scale"),
    (r"\.traffic\.usage_intensity\..*\.weight$",   "usage_mix"),
    (r"\.traffic\.service_mix_name$",              "service_mix"),
    (r"\.traffic\.service_types\..*\.weight$",     "service_mix"),
    (r"\.background\.device_bg_class\..*\.weight$", "bg_mix"),
    (r"\.topology\.resident_ues$",                 "residents"),
    (r"\.topology\.initial_nonresident_ues$",      "residents"),
    (r"\.rrc\.inactivity_timer_s$",                "rrc_timer"),
    (r"\.drx_miss_prob$",                          "drx_miss"),
    (r"release_inference\.false_negative_prob$",   "release_fn"),
    (r"release_inference\.false_positive_rate$",   "release_fp"),
    (r"release_inference\.mean_delay_s$",          "release_delay"),
]

# condition -> factors it may change
EXPECT = {
    **{f"arr_{k}": {"arrival_profile"} for k in ("resident", "office", "transport")},
    **{f"site_{k}": {"arrival_profile", "dwell_mix", "usage_mix", "service_mix"}
       for k in ("resident", "office", "transport")},
    **{f"scale_{k}": {"scale", "residents"} for k in ("tiny", "small", "medium", "xlarge")},
    **{f"mix_{k}": {"service_mix"} for k in ("voice_heavy", "streaming_heavy", "browsing_heavy")},
    **{f"timer_{k}": {"rrc_timer"} for k in ("5", "15", "30")},
    **{f"noise_drx_{k}": {"drx_miss"} for k in ("000", "010", "020")},
    **{f"noise_relfn_{k}": {"release_fn"} for k in ("000", "010", "020")},
    **{f"noise_relfp_{k}": {"release_fp"} for k in ("0000", "0005", "0010")},
    **{f"noise_reldelay_{k}": {"release_delay"} for k in ("00", "30", "50")},
    **{f"dwell_scale_{k}": {"dwell_scale"} for k in ("05", "20")},
    **{f"dwellmix_{k}": {"dwell_mix"}
       for k in ("transient_heavy", "stationary_heavy", "homogeneous")},
    **{f"usagemix_{k}": {"usage_mix"}
       for k in ("low_heavy", "high_heavy", "homogeneous")},
    **{f"resident_{k}": {"residents"} for k in ("15", "60")},
    **{f"bg_{k}": {"bg_mix"} for k in ("chatty_heavy", "quiet_heavy")},
    "main_bonly": set(),          # the default setting itself
}

# conditions run in the over-the-air view only
B_ONLY = {n for n in EXPECT if n.startswith("noise_")}


def flat(d, p=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{p}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        elif isinstance(v, list):
            out[key] = json.dumps(v, sort_keys=True)
        else:
            out[key] = v
    return out


def factor_of(path: str):
    for pat, name in FACTORS:
        if re.search(pat, path):
            return name
    return f"UNMAPPED:{path}"


def main() -> int:
    ap = argparse.ArgumentParser(description="one changed factor per condition")
    ap.add_argument("--prefix", default="robust_s3c5_cal")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="list the changed configuration values of every condition")
    args = ap.parse_args()

    def load(name):
        f = f"{args.prefix}_{name}/resolved_config.json"
        return flat(json.load(open(f))) if os.path.exists(f) else None

    default = {"AB": load("main"), "B": load("main_bonly")}
    if default["AB"] is None:
        raise SystemExit(f"{args.prefix}_main/resolved_config.json not found")

    bad, checked = [], 0
    for d in sorted(glob.glob(f"{args.prefix}_*/")):
        name = d.rstrip("/")[len(args.prefix) + 1:]
        if "__s" in name or name == "main":
            continue
        cur = load(name)
        if cur is None:
            continue
        base = default["B"] if (name in B_ONLY and default["B"]) else default["AB"]

        leaves = sorted(k for k in set(base) | set(cur) if base.get(k) != cur.get(k))
        moved, unmapped = set(), []
        for k in leaves:
            a = factor_of(k)
            if a is None:
                continue
            if a.startswith("UNMAPPED:"):
                unmapped.append(k)
            else:
                moved.add(a)

        checked += 1
        want = EXPECT.get(name)
        if want is None:
            bad.append(f"{name}: not in the table of expected factors")
            status = "UNKNOWN"
        elif unmapped:
            bad.append(f"{name}: unrecognised value(s) changed: {unmapped[:4]}")
            status = "UNMAPPED"
        elif not moved and want:
            bad.append(f"{name}: nothing changed")
            status = "NO-OP"
        elif moved - want:
            bad.append(f"{name}: unexpected factor {sorted(moved - want)} (allowed {sorted(want)})")
            status = "EXTRA"
        else:
            status = "ok"
        tag = "  (joint site profile)" if name.startswith("site_") else ""
        print(f"  {status:8} {name:26} factors={sorted(moved) or ['(none)']}{tag}")
        if args.verbose and leaves:
            for k in leaves:
                print(f"             {k}: {base.get(k)!r} -> {cur.get(k)!r}")

    print(f"\n  checked {checked} conditions")
    if bad:
        print(f"  problems ({len(bad)}):")
        for b in bad:
            print(f"    - {b}")
        return 1
    print("  every condition changes its own factor only (site_* a joint site profile)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
