"""Generate a small synthetic flow dataset so you can run the pipeline end-to-end
before downloading a real one. NOT for results — just to prove the plumbing works.

    python src/make_sample_data.py            # -> data/sample.csv
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def _normal(n):
    return pd.DataFrame({
        "duration": RNG.exponential(2.0, n),
        "src_bytes": RNG.exponential(500, n),
        "dst_bytes": RNG.exponential(1500, n),
        "pkts": RNG.poisson(12, n),
        "rate": RNG.normal(50, 15, n).clip(0),
        "mean_iat": RNG.normal(0.1, 0.03, n).clip(0),
        "syn_flags": RNG.poisson(1, n),
        "proto": RNG.choice(["tcp", "udp", "icmp"], n, p=[0.7, 0.25, 0.05]),
        "label": "normal",
    })


def _attack(n, cat, **shift):
    base = _normal(n)
    for col, (mul, add) in shift.items():
        base[col] = base[col] * mul + add
    base["label"] = cat
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sample.csv")
    ap.add_argument("--n", type=int, default=4000, help="normal flows (attacks are ~40% more)")
    args = ap.parse_args()

    parts = [_normal(args.n)]
    # each attack family shifts a few features in a distinctive way
    parts.append(_attack(args.n // 4, "portscan", pkts=(0.2, 1), src_bytes=(0.1, 0), syn_flags=(8, 5)))
    parts.append(_attack(args.n // 4, "dos", rate=(6, 200), pkts=(5, 50), duration=(0.2, 0)))
    parts.append(_attack(args.n // 5, "bruteforce", dst_bytes=(0.3, 0), pkts=(2, 10), mean_iat=(0.2, 0)))
    parts.append(_attack(args.n // 6, "exfil", src_bytes=(20, 5000), duration=(4, 5)))

    df = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} flows to {args.out}  "
          f"({(df.label != 'normal').mean():.0%} attack, {df.label.nunique()} classes)")


if __name__ == "__main__":
    main()
