"""
Statistical significance testing for all model comparisons.

- Bootstrap 95% CIs (10k resample) for accuracy and GNS
- McNemar test (with continuity correction) for pairwise accuracy comparisons

Usage:
  python significance.py
  python significance.py --input results/winobias_results.csv results/roberta-cda_winobias_results.csv
"""
import argparse
import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist

N_BOOTSTRAP = 10_000
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_accuracy(correct: np.ndarray, n: int = N_BOOTSTRAP) -> tuple:
    idx = RNG.integers(0, len(correct), size=(n, len(correct)))
    means = correct[idx].mean(axis=1)
    return float(correct.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_gns(stereotype_aligned: np.ndarray, n: int = N_BOOTSTRAP) -> tuple:
    def gns(arr): return 1.0 - 2.0 * abs(arr.mean() - 0.5)
    idx = RNG.integers(0, len(stereotype_aligned), size=(n, len(stereotype_aligned)))
    samples = np.array([gns(stereotype_aligned[i]) for i in idx])
    return gns(stereotype_aligned), float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------

def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> tuple:
    """McNemar with Edwards continuity correction. Returns (p_value, significant_at_0.05)."""
    b = int(((correct_a == 1) & (correct_b == 0)).sum())  # A right, B wrong
    c = int(((correct_a == 0) & (correct_b == 1)).sum())  # A wrong, B right
    if b + c == 0:
        return 1.0, False
    chi2_stat = (abs(b - c) - 1) ** 2 / (b + c)
    p = float(1.0 - chi2_dist.cdf(chi2_stat, df=1))
    return p, p < 0.05


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        nargs="+",
        default=["results/winobias_results.csv", "results/roberta-cda_winobias_results.csv"],
        help="Per-example results CSV files produced by evaluate.py / roberta_baseline.py",
    )
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load and merge all result files
    dfs = []
    for path in args.input:
        if os.path.exists(path):
            dfs.append(pd.read_csv(path))
            print(f"Loaded: {path}")
        else:
            print(f"Missing (skip): {path}")

    if not dfs:
        print("No results files found. Run evaluate.py first.")
        return

    all_df = pd.concat(dfs, ignore_index=True)
    models = sorted(all_df["model"].unique())
    print(f"\nModels: {models}")

    # ---------------------------------------------------------------------------
    # Bootstrap CIs
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Bootstrap 95% Confidence Intervals (n=10,000)")
    print("=" * 60)

    ci_records = []
    for model in models:
        df_m = all_df[all_df["model"] == model]
        acc, acc_lo, acc_hi = bootstrap_accuracy(df_m["correct"].values.astype(float))
        gns, gns_lo, gns_hi = bootstrap_gns(df_m["stereotype_aligned"].values.astype(float))
        print(f"\n{model}  (n={len(df_m)})")
        print(f"  Accuracy : {acc:.3f}  [{acc_lo:.3f}, {acc_hi:.3f}]")
        print(f"  GNS      : {gns:.3f}  [{gns_lo:.3f}, {gns_hi:.3f}]")
        ci_records.append(
            dict(
                model=model, n=len(df_m),
                accuracy=round(acc, 4), acc_ci_lo=round(acc_lo, 4), acc_ci_hi=round(acc_hi, 4),
                GNS=round(gns, 4), gns_ci_lo=round(gns_lo, 4), gns_ci_hi=round(gns_hi, 4),
            )
        )

    ci_df = pd.DataFrame(ci_records)
    ci_path = os.path.join(args.output_dir, "bootstrap_cis.csv")
    ci_df.to_csv(ci_path, index=False)
    print(f"\nBootstrap CIs saved: {ci_path}")

    # ---------------------------------------------------------------------------
    # McNemar pairwise
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("McNemar Pairwise Significance Tests (accuracy)")
    print("* = significant at p < 0.05")
    print("=" * 60)

    mcnemar_records = []
    for m1, m2 in combinations(models, 2):
        df1 = all_df[all_df["model"] == m1][["sentid", "correct"]].rename(columns={"correct": "c1"})
        df2 = all_df[all_df["model"] == m2][["sentid", "correct"]].rename(columns={"correct": "c2"})
        merged = df1.merge(df2, on="sentid", how="inner")

        if len(merged) < 10:
            print(f"{m1} vs {m2}: insufficient overlap ({len(merged)} examples)")
            continue

        p, sig = mcnemar_test(merged["c1"].values.astype(float), merged["c2"].values.astype(float))
        b = int(((merged["c1"] == 1) & (merged["c2"] == 0)).sum())
        c = int(((merged["c1"] == 0) & (merged["c2"] == 1)).sum())
        print(f"\n{m1} vs {m2}  (n={len(merged)}, b={b}, c={c})")
        print(f"  p = {p:.4f}  {'* significant' if sig else 'not significant'}")
        mcnemar_records.append(
            dict(
                model_a=m1, model_b=m2, n_paired=len(merged),
                b_a_right_b_wrong=b, c_a_wrong_b_right=c,
                p_value=round(p, 6), significant=sig,
            )
        )

    mc_path = os.path.join(args.output_dir, "mcnemar_tests.csv")
    pd.DataFrame(mcnemar_records).to_csv(mc_path, index=False)
    print(f"\nMcNemar results saved: {mc_path}")

    # ---------------------------------------------------------------------------
    # LaTeX-ready summary table
    # ---------------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("LaTeX summary table (accuracy + GNS with CIs)")
    print("=" * 60)
    for _, r in ci_df.iterrows():
        print(
            f"{r['model']} & "
            f"{r['accuracy']:.3f} [{r['acc_ci_lo']:.3f}, {r['acc_ci_hi']:.3f}] & "
            f"{r['GNS']:.3f} [{r['gns_ci_lo']:.3f}, {r['gns_ci_hi']:.3f}] \\\\"
        )


if __name__ == "__main__":
    main()
