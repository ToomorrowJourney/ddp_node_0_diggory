"""Generate comparison charts for (1) Load Test single vs cluster and (2) DDP 3-seed scaling."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_locust_aggregated(csv_path):
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row.get("Name") == "Aggregated":
                requests = float(row.get("Request Count", 0) or 0)
                failures = float(row.get("Failure Count", 0) or 0)
                rps = float(row.get("Requests/s", 0) or 0)
                p95 = float(row.get("95%", 0) or 0)
                fail_pct = (failures / requests * 100.0) if requests > 0 else 0.0
                return {
                    "requests": requests,
                    "failures": failures,
                    "rps": rps,
                    "p95_ms": p95,
                    "failure_rate_pct": fail_pct,
                }
    raise ValueError(f"Aggregated row not found in {csv_path}")


def plot_loadtest(loadtest_dir, output_path):
    loadtest_dir = Path(loadtest_dir)
    users_list = [100, 300, 500]
    series = {}
    for mode in ("single", "cluster"):
        rows = []
        for users in users_list:
            stats_csv = loadtest_dir / f"{mode}_{users}u" / "stats_stats.csv"
            if not stats_csv.is_file():
                rows.append(None)
            else:
                rows.append(load_locust_aggregated(stats_csv))
        if any(item is not None for item in rows):
            series[mode] = rows

    if not series:
        print(f"[plot_results] Skipping load test plot: no stats_stats.csv found in {loadtest_dir}")
        return None

    x = np.arange(len(users_list))
    width = 0.35
    colors = {"single": "#64748b", "cluster": "#2563eb"}
    labels = {"single": "Single (1 replica · Node 0)", "cluster": "Cluster (4 replicas · 2 nodes)"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=150)
    metrics = [
        ("rps", "Throughput (Requests/s)", "RPS", "{:.1f}"),
        ("p95_ms", "p95 Latency (ms)", "ms", "{:.0f}"),
        ("failure_rate_pct", "Failure Rate (%)", "%", "{:.2f}%"),
    ]

    legend_handles = []
    for ax_idx, (ax, (key, title, ylabel, fmt)) in enumerate(zip(axes, metrics)):
        max_val = 0.0
        for offset_idx, mode in enumerate(("single", "cluster")):
            if mode not in series:
                continue
            vals = [item[key] if item is not None else 0.0 for item in series[mode]]
            max_val = max(max_val, max(vals, default=0.0))
            offset = -width / 2 if offset_idx == 0 else width / 2
            bars = ax.bar(x + offset, vals, width, label=labels[mode], color=colors[mode])
            if ax_idx == 0:
                legend_handles.append(bars)
            for bar, item in zip(bars, series[mode]):
                if item is None:
                    continue
                height = bar.get_height()
                ax.annotate(
                    fmt.format(height),
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x, [f"{u} users" for u in users_list])
        ax.set_ylabel(ylabel)
        if key == "failure_rate_pct" and max_val == 0.0:
            ax.set_ylim(0, 5.0)
        elif max_val > 0:
            ax.set_ylim(0, max_val * 1.18)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "UNSW-NB15 IDS Load Test: Single vs 2-Node Cluster",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.92),
            ncol=2,
            frameon=False,
            fontsize=9.5,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    print(f"[plot_results] Saved load test chart -> {output_path}")
    return output_path


def plot_ddp_scaling(summary_csv, output_path):
    summary_csv = Path(summary_csv)
    if not summary_csv.is_file():
        print(f"[plot_results] Skipping DDP scaling plot: {summary_csv} not found")
        return None

    with summary_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        print(f"[plot_results] Skipping DDP scaling plot: {summary_csv} is empty")
        return None

    order = ["r1_t1", "r1_t2", "r2_t1", "r2_t2"]
    row_map = {row["config"]: row for row in rows}
    configs = [cfg for cfg in order if cfg in row_map] + [
        row["config"] for row in rows if row["config"] not in order
    ]
    ordered = [row_map[cfg] for cfg in configs]

    x = np.arange(len(ordered))
    palette = ["#475569", "#0f766e", "#2563eb", "#7c3aed"]
    colors = [palette[i % len(palette)] for i in range(len(ordered))]

    wall_mean = [float(r["training_wall_seconds_mean"]) for r in ordered]
    wall_std = [float(r["training_wall_seconds_std"]) for r in ordered]
    speed_mean = [float(r["speedup_vs_r1_t1_mean"]) for r in ordered]
    rps_mean = [float(r["rows_per_second_mean"]) for r in ordered]
    rps_std = [float(r["rows_per_second_std"]) for r in ordered]
    mf1_mean = [float(r["val_macro_f1_mean"]) for r in ordered]
    mf1_std = [float(r["val_macro_f1_std"]) for r in ordered]
    rare_mean = [float(r["rare_macro_f1_mean"]) for r in ordered]
    rare_std = [float(r["rare_macro_f1_std"]) for r in ordered]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=150)

    bars0 = axes[0].bar(x, wall_mean, yerr=wall_std, capsize=4, color=colors)
    max_wall = max((m + s for m, s in zip(wall_mean, wall_std)), default=1.0)
    axes[0].set_ylim(0, max_wall * 1.24)
    for bar, err, spd in zip(bars0, wall_std, speed_mean):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.1f}s\n({spd:.2f}x)",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_title("Training Wall Time & Speedup vs r1_t1", fontweight="bold")
    axes[0].set_xticks(x, configs)
    axes[0].set_ylabel("Seconds (lower is better)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    bars1 = axes[1].bar(x, rps_mean, yerr=rps_std, capsize=4, color=colors)
    max_rps = max((m + s for m, s in zip(rps_mean, rps_std)), default=1.0)
    axes[1].set_ylim(0, max_rps * 1.20)
    for bar, err in zip(bars1, rps_std):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_title("Median Training Throughput (rows/s)", fontweight="bold")
    axes[1].set_xticks(x, configs)
    axes[1].set_ylabel("Rows / second")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    width = 0.35
    axes[2].bar(x - width / 2, mf1_mean, width, yerr=mf1_std, capsize=4, label="Val Macro-F1", color="#2563eb")
    axes[2].bar(x + width / 2, rare_mean, width, yerr=rare_std, capsize=4, label="Rare Macro-F1", color="#0ea5e9")
    axes[2].set_title("Validation Quality (3-Seed Mean ± Std)", fontweight="bold")
    axes[2].set_xticks(x, configs)
    axes[2].set_ylim(0, 0.78)
    axes[2].set_ylabel("F1 Score")
    axes[2].legend(loc="upper right", frameon=False, fontsize=8.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("UNSW-NB15 DDP 3-Seed Scaling (Seeds 42, 43, 44 · α=0.25 · Batch 256 · 8 Epochs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white")
    plt.close(fig)
    print(f"[plot_results] Saved DDP scaling chart -> {output_path}")
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--loadtest-dir",
        type=Path,
        default=Path("deploy/loadtest_results"),
        help="Directory containing <mode>_<users>u/stats_stats.csv",
    )
    parser.add_argument(
        "--loadtest-out",
        type=Path,
        default=Path("deploy/loadtest_results/loadtest_single_vs_cluster.png"),
    )
    parser.add_argument(
        "--ddp-summary",
        type=Path,
        default=Path("archive/distributed_training_starter/outputs/multiseed_scaling_summary.csv"),
    )
    parser.add_argument(
        "--ddp-out",
        type=Path,
        default=Path("archive/distributed_training_starter/figures/ddp_multiseed_scaling.png"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    plot_loadtest(args.loadtest_dir, args.loadtest_out)
    plot_ddp_scaling(args.ddp_summary, args.ddp_out)


if __name__ == "__main__":
    main()
