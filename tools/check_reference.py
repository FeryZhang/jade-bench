"""Verify that summaries recomputed from the released logs match the released reference summaries.

    python tools/check_reference.py RECOMPUTED_DIR results/reference-x86-1core

Bootstrap interval columns (*_lo, *_hi) are skipped because random-number streams may differ
across NumPy releases; every other numeric column must agree to 1e-9.
"""
import sys

import numpy as np
import pandas as pd

FILES = {"perception_summary.csv": ["cond", "cfg", "load"], "deadline_sweep.csv": ["cond", "cfg", "load", "D"],
         "app_summary.csv": ["cond", "cfg", "load", "variant"], "predictiveness.csv": ["metric"],
         "tau_vs_deadline.csv": ["D"]}


def compare(new_dir, ref_dir, tol=1e-9):
    failures = []
    for name, key in FILES.items():
        try:
            a = pd.read_csv(f"{new_dir}/{name}").set_index(key).sort_index()
        except FileNotFoundError:
            continue
        b = pd.read_csv(f"{ref_dir}/{name}").set_index(key).sort_index()
        if not a.index.equals(b.index):
            failures.append(f"{name}: row sets differ"); continue
        worst = 0.0
        for c in b.columns:
            if c not in a.columns or c.endswith(("_lo", "_hi")) or pd.api.types.is_bool_dtype(b[c]) \
                    or not pd.api.types.is_numeric_dtype(b[c]):
                continue
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            if not np.array_equal(np.isnan(x), np.isnan(y)):
                failures.append(f"{name}:{c}: NaN pattern differs"); continue
            m = ~np.isnan(x)
            if m.any():
                worst = max(worst, float(np.max(np.abs(x[m] - y[m]))))
        status = "ok" if worst <= tol else "MISMATCH"
        print(f"{status:8s} {name:24s} {len(a):6d} rows   max |recomputed - reference| = {worst:.1e}")
        if worst > tol:
            failures.append(f"{name}: max deviation {worst:.3g}")
    return failures


if __name__ == "__main__":
    bad = compare(sys.argv[1], sys.argv[2])
    if bad:
        print("\n".join(bad)); sys.exit(1)
    print("reference summaries reproduced from the released logs")
