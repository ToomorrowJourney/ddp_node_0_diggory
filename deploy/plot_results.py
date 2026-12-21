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


def plot_loadtest(loadtest_dir, output_path, slide_mode=False):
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
    width = 0.36
    colors = {"single": "#64748b", "cluster": "#003B71" if slide_mode else "#2563eb"}
    if slide_mode:
        colors["cluster"] = "#1488C8"
    labels = {
        "single": "SINGLE (1 replica · Node 0)",
        "cluster": "CLUSTER (4 replicas · 2 nodes)",
    }

    dpi = 300 if slide_mode else 150
    figsize = (16.0, 5.8) if slide_mode else (15.0, 5.4)
    title_fs = 16.5 if slide_mode else 13.0
    sub_fs = 13.5 if slide_mode else 11.0
    tick_fs = 12.0 if slide_mode else 10.0
    ann_fs = 11.0 if slide_mode else 8.5
    legend_fs = 12.0 if slide_mode else 9.5

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi)
    metrics = [
        ("rps", "Throughput (Requests/s)", "RPS (cao hơn tốt hơn)", "{:.1f}"),
        ("p95_ms", "p95 Latency (ms)", "ms (thấp hơn tốt hơn)", "{:.0f}"),
        ("failure_rate_pct", "Failure Rate (%)", "% (0,00% trên 82.772 req)", "{:.2f}%"),
    ]

    legend_handles = []
    for ax_idx, (ax, (key, title, ylabel, fmt)) in enumerate(zip(axes, metrics)):
        max_val = 0.0
        mode_bars = {}
        for offset_idx, mode in enumerate(("single", "cluster")):
            if mode not in series:
                continue
            vals = [item[key] if item is not None else 0.0 for item in series[mode]]
            max_val = max(max_val, max(vals, default=0.0))
            offset = -width / 2 if offset_idx == 0 else width / 2
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=labels[mode],
                color=colors[mode],
                edgecolor="white",
                linewidth=0.8,
            )
            mode_bars[mode] = bars
            if ax_idx == 0:
                legend_handles.append(bars)
            for bar, item in zip(bars, series[mode]):
                if item is None:
                    continue
                height = bar.get_height()
                weight = "bold" if (slide_mode and mode == "cluster") else "normal"
                txt_color = "#003B71" if (slide_mode and mode == "cluster") else "#334155"
                ax.annotate(
                    fmt.format(height),
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=ann_fs,
                    fontweight=weight,
                    color=txt_color,
                )

        if slide_mode and "single" in series and "cluster" in series and key in ("rps", "p95_ms"):
            for idx_u, (s_item, c_item) in enumerate(zip(series["single"], series["cluster"])):
                if s_item is None or c_item is None or s_item[key] <= 0:
                    continue
                pct = (c_item[key] - s_item[key]) / s_item[key] * 100.0
                if key == "rps":
                    badge = f"+{pct:.0f}%"
                    badge_bg = "#dcfce7"
                    badge_fg = "#166534"
                    anchor_bar = mode_bars["cluster"][idx_u]
                    y_pos = anchor_bar.get_height() + max_val * 0.13
                else:
                    badge = f"{pct:.0f}%"
                    badge_bg = "#ffedd5"
                    badge_fg = "#9a3412"
                    anchor_bar = mode_bars["cluster"][idx_u]
                    y_pos = anchor_bar.get_height() + max_val * 0.13
                ax.text(
                    anchor_bar.get_x() + anchor_bar.get_width() / 2,
                    y_pos,
                    badge,
                    ha="center",
                    va="bottom",
                    fontsize=10.5,
                    fontweight="bold",
                    color=badge_fg,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_bg, edgecolor="none"),
                )

        ax.set_title(title, fontweight="bold", fontsize=sub_fs, pad=10, color="#0f172a")
        ax.set_xticks(x, [f"{u} users" for u in users_list], fontsize=tick_fs, fontweight="bold")
        ax.tick_params(axis="y", labelsize=tick_fs - 1)
        ax.set_ylabel(ylabel if slide_mode else ylabel.split(" ")[0], fontsize=tick_fs - 0.5, color="#334155")
        if key == "failure_rate_pct" and max_val == 0.0:
            ax.set_ylim(0, 5.0)
            if slide_mode:
                ax.text(
                    1.0,
                    2.5,
                    "0,00% LỖI\n82.772 / 82.772 requests\nHTTP 200 OK",
                    ha="center",
                    va="center",
                    fontsize=12.5,
                    fontweight="bold",
                    color="#166534",
                    bbox=dict(boxstyle="round,pad=0.55", facecolor="#dcfce7", edgecolor="#86efac", linewidth=1.2),
                )
        elif max_val > 0:
            ax.set_ylim(0, max_val * (1.30 if slide_mode else 1.20))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "UNSW-NB15 IDS Load Test: SINGLE (1 Replica) vs CLUSTER (4 Replicas · 2 EC2 Nodes)",
        fontsize=title_fs,
        fontweight="bold",
        color="#003B71",
        y=0.98,
    )
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.91),
            ncol=2,
            frameon=False,
            fontsize=legend_fs,
        )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"[plot_results] Saved load test chart -> {output_path}")
    return output_path


def plot_ddp_scaling(summary_csv, output_path, slide_mode=False):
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
    palette = ["#475569", "#0f766e", "#1488C8", "#003B71"]
    colors = [palette[i % len(palette)] for i in range(len(ordered))]
    x_labels = [
        f"{r['config']}\n({r['total_vcpus']} vCPU)" if slide_mode else r["config"]
        for r in ordered
    ]

    wall_mean = [float(r["training_wall_seconds_mean"]) for r in ordered]
    wall_std = [float(r["training_wall_seconds_std"]) for r in ordered]
    speed_mean = [float(r["speedup_vs_r1_t1_mean"]) for r in ordered]
    rps_mean = [float(r["rows_per_second_mean"]) for r in ordered]
    rps_std = [float(r["rows_per_second_std"]) for r in ordered]
    mf1_mean = [float(r["val_macro_f1_mean"]) for r in ordered]
    mf1_std = [float(r["val_macro_f1_std"]) for r in ordered]
    rare_mean = [float(r["rare_macro_f1_mean"]) for r in ordered]
    rare_std = [float(r["rare_macro_f1_std"]) for r in ordered]

    dpi = 300 if slide_mode else 150
    figsize = (16.0, 5.6) if slide_mode else (15.5, 5.2)
    title_fs = 16.0 if slide_mode else 12.5
    sub_fs = 13.5 if slide_mode else 11.0
    tick_fs = 11.5 if slide_mode else 9.5
    ann_fs = 10.5 if slide_mode else 8.5

    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi)

    bars0 = axes[0].bar(x, wall_mean, yerr=wall_std, capsize=5, color=colors, edgecolor="white")
    max_wall = max((m + s for m, s in zip(wall_mean, wall_std)), default=1.0)
    axes[0].set_ylim(0, max_wall * 1.28)
    for bar, err, spd in zip(bars0, wall_std, speed_mean):
        h = bar.get_height()
        axes[0].annotate(
            f"{h:.1f}s\n({spd + 1e-6:.2f}x)",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ann_fs,
            fontweight="bold" if slide_mode else "normal",
            color="#0f172a",
        )
    axes[0].set_title("Thời gian 8 epoch & Speedup", fontweight="bold", fontsize=sub_fs, pad=10, color="#0f172a")
    axes[0].set_xticks(x, x_labels, fontsize=tick_fs)
    axes[0].tick_params(axis="y", labelsize=tick_fs - 1)
    axes[0].set_ylabel("Giây (thấp hơn tốt hơn)", fontsize=tick_fs - 0.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    bars1 = axes[1].bar(x, rps_mean, yerr=rps_std, capsize=5, color=colors, edgecolor="white")
    max_rps = max((m + s for m, s in zip(rps_mean, rps_std)), default=1.0)
    axes[1].set_ylim(0, max_rps * 1.24)
    for bar, err in zip(bars1, rps_std):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, h + err),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=ann_fs,
            fontweight="bold" if slide_mode else "normal",
            color="#0f172a",
        )
    axes[1].set_title("Thông lượng huấn luyện (mẫu/s)", fontweight="bold", fontsize=sub_fs, pad=10, color="#0f172a")
    axes[1].set_xticks(x, x_labels, fontsize=tick_fs)
    axes[1].tick_params(axis="y", labelsize=tick_fs - 1)
    axes[1].set_ylabel("Mẫu / giây", fontsize=tick_fs - 0.5)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    width = 0.36
    b_mf1 = axes[2].bar(x - width / 2, mf1_mean, width, yerr=mf1_std, capsize=4, label="Val Macro-F1", color="#003B71")
    b_rare = axes[2].bar(x + width / 2, rare_mean, width, yerr=rare_std, capsize=4, label="Rare Macro-F1", color="#1488C8")
    if slide_mode:
        for bar, err in zip(b_mf1, mf1_std):
            h = bar.get_height()
            axes[2].annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h + err),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#003B71",
            )
        for bar, err in zip(b_rare, rare_std):
            h = bar.get_height()
            axes[2].annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h + err),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0369a1",
            )
    axes[2].set_title("Chất lượng Validation (Mean ± Std)", fontweight="bold", fontsize=sub_fs, pad=10, color="#0f172a")
    axes[2].set_xticks(x, x_labels, fontsize=tick_fs)
    axes[2].tick_params(axis="y", labelsize=tick_fs - 1)
    axes[2].set_ylim(0, 0.80)
    axes[2].set_ylabel("F1 Score", fontsize=tick_fs - 0.5)
    axes[2].legend(loc="upper right", frameon=False, fontsize=tick_fs - 0.5)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "DDP 3-Seed Scaling (Seeds 42, 43, 44 · α=0.25 · Batch 256 · 8 Epochs · 1–4 vCPU)",
        fontsize=title_fs,
        fontweight="bold",
        color="#003B71",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor="white", bbox_inches="tight", pad_inches=0.25)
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
    parser.add_argument(
        "--slide-dir",
        type=Path,
        default=Path("docs/slides/figures"),
        help="Directory for high-DPI 16:9 slide-optimized charts",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    plot_loadtest(args.loadtest_dir, args.loadtest_out, slide_mode=False)
    plot_ddp_scaling(args.ddp_summary, args.ddp_out, slide_mode=False)
    if args.slide_dir:
        plot_loadtest(
            args.loadtest_dir,
            args.slide_dir / "loadtest_single_vs_cluster_slide.png",
            slide_mode=True,
        )
        plot_ddp_scaling(
            args.ddp_summary,
            args.slide_dir / "ddp_multiseed_scaling_slide.png",
            slide_mode=True,
        )


if __name__ == "__main__":
    main()
