import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_histories(root):
    root = Path(root)
    out = {}
    for hist_path in sorted(root.glob("*/history.csv")):
        out[hist_path.parent.name] = pd.read_csv(hist_path)
    return out


def plot_metric(histories, metric, ylabel, output_prefix):
    plt.figure(figsize=(7.2, 5.0))
    for name, df in histories.items():
        if metric not in df.columns:
            continue
        plt.plot(df["epoch"], df[metric], linewidth=1.4, label=name)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    plt.savefig(f"{output_prefix}.png", dpi=300, bbox_inches="tight")
    plt.close()


def collect_eval_metrics(root):
    rows = []
    for p in sorted(Path(root).glob("*/eval_metrics.json")):
        with open(p, "r", encoding="utf-8") as f:
            x = json.load(f)
        x["run"] = p.parent.name
        rows.append(x)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="tc_stvcr_results")
    p.add_argument("--outdir", default=None)
    args = p.parse_args()

    root = Path(args.root)
    outdir = Path(args.outdir) if args.outdir else root / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    histories = load_histories(root)
    if not histories:
        raise SystemExit("No */history.csv files found.")

    plot_metric(
        histories,
        "loss_total",
        "Total loss",
        outdir / "Fig_loss_total",
    )
    plot_metric(
        histories,
        "loss_match",
        "Distribution matching loss",
        outdir / "Fig_loss_match",
    )
    plot_metric(
        histories,
        "loss_wfr",
        "WFR dynamic action",
        outdir / "Fig_loss_wfr",
    )
    plot_metric(
        histories,
        "loss_tc",
        "Trajectory-consistency loss",
        outdir / "Fig_loss_tc",
    )
    plot_metric(
        histories,
        "epoch_seconds",
        "Seconds per epoch",
        outdir / "Fig_runtime",
    )
    plot_metric(
        histories,
        "rss_mb",
        "Resident memory (MB)",
        outdir / "Fig_memory",
    )

    # Last-10-epoch summary.
    summary = []
    for name, df in histories.items():
        tail = df.tail(min(10, len(df)))
        summary.append(
            {
                "run": name,
                "loss_total_last10": tail["loss_total"].mean(),
                "loss_match_last10": tail["loss_match"].mean(),
                "loss_wfr_last10": tail["loss_wfr"].mean(),
                "loss_tc_last10": tail["loss_tc"].mean(),
                "sec_per_epoch_last10": tail["epoch_seconds"].mean(),
                "rss_mb_max": df["rss_mb"].max(),
            }
        )
    pd.DataFrame(summary).to_csv(
        outdir / "training_summary.csv", index=False
    )

    eval_df = collect_eval_metrics(root)
    if len(eval_df):
        eval_df.to_csv(outdir / "evaluation_summary.csv", index=False)

    print("Figures and summaries written to:", outdir)


if __name__ == "__main__":
    main()
