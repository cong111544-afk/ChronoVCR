import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="tc_stvcr_results")
    p.add_argument("--outdir", default=None)
    args = p.parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir) if args.outdir else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for metric_path in sorted(root.glob("*/eval_metrics.json")):
        run_dir = metric_path.parent
        cfg_path = run_dir / "config.json"
        if not cfg_path.exists():
            continue

        with open(metric_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        acc_total = (
            metrics["mean_acc_spatial"]
            + float(cfg.get("alpha_exp", 0.02)) * metrics["mean_acc_gene"]
        )

        rows.append(
            {
                "run": run_dir.name,
                "fit_ot": metrics["mean_local_ot"],
                "acc_total": acc_total,
                "acc_spatial": metrics["mean_acc_spatial"],
                "acc_gene": metrics["mean_acc_gene"],
                "lambda_tc": cfg.get("lambda_tc", 0.0),
                "reg_type": cfg.get("reg_type", "unknown"),
            }
        )

    if not rows:
        raise SystemExit(
            "No evaluated runs found. Run evaluate_checkpoint.py first."
        )

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "pareto_summary.csv", index=False)

    plt.figure(figsize=(7.0, 5.2))
    plt.scatter(df["acc_total"], df["fit_ot"], s=42)
    for _, r in df.iterrows():
        plt.annotate(
            r["run"],
            (r["acc_total"], r["fit_ot"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    plt.xlabel("Trajectory acceleration (lower is smoother)")
    plt.ylabel("Local OT mismatch (lower is better fit)")
    plt.tight_layout()
    plt.savefig(outdir / "Fig_pareto_ot_vs_acceleration.pdf", bbox_inches="tight")
    plt.savefig(
        outdir / "Fig_pareto_ot_vs_acceleration.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    print("Wrote:", outdir / "pareto_summary.csv")
    print("Wrote Pareto figure to:", outdir)


if __name__ == "__main__":
    main()
