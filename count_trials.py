#!/usr/bin/env python3
"""
count_trials.py: number of completed trials of every study in an Optuna journal file.

Every worker of run_tuning_parallel.sh adds its share of trials to the study it opens, so
the count shows whether a study has the 48 completed trials of the paper before a search
is continued or its selected configuration is used.

    python count_trials.py tune_s3c5.journal tune_s3c5_cal.journal
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

# operation codes of the journal (optuna/storages/journal/_storage.py)
CREATE_STUDY = 0
CREATE_TRIAL = 4
COMPLETE = 1          # TrialState.COMPLETE


def count(path: Path):
    name_of_id: dict[int, str] = {}
    next_id = 0
    trial_study: dict[int, int] = {}
    next_trial = 0
    complete = collections.Counter()
    started = collections.Counter()
    bad_lines = 0

    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            op = rec.get("op_code")

            # Every worker that opens a study writes a creation record with the same name;
            # the first one gets the study id.
            if op == CREATE_STUDY and "study_name" in rec:
                nm = rec["study_name"]
                if nm not in name_of_id.values():
                    name_of_id[next_id] = nm
                    next_id += 1

            # Trial ids follow the order of the creation records and are not written.
            elif op == CREATE_TRIAL:
                trial_study[next_trial] = rec.get("study_id")
                started[rec.get("study_id")] += 1
                next_trial += 1

            elif "state" in rec and "trial_id" in rec:
                if rec["state"] == COMPLETE:
                    complete[trial_study.get(rec["trial_id"])] += 1

    print(f"\n{path}  ({path.stat().st_size:,} bytes)")
    if bad_lines:
        print(f"  note: {bad_lines} unparseable line(s)")
    if not name_of_id:
        print("  no studies")
        return {}
    out = {}
    for sid, nm in sorted(name_of_id.items()):
        c, s = complete[sid], started[sid]
        flag = "" if c == s else f"   ({s - c} started, not completed)"
        print(f"  {nm:34} COMPLETE={c:3}{flag}")
        out[nm] = c
    return out


def main() -> int:
    args = [Path(a) for a in sys.argv[1:]]
    if not args:
        print(__doc__)
        return 2
    for p in args:
        if not p.exists():
            print(f"\n{p}  does not exist")
            continue
        count(p)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
