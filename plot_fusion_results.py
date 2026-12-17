"""Render the fusion comparisons and describe fixed-model outer-test weights."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
FULL = "hierarchical_pair_anchor_v25_full"
PARTICIPANTS = [f"P{i:02d}" for i in range(1, 13)]
BRANCHES = ["Direct EEG", "Direct MEG", "Paired interaction", "Bidirectional fusion"]
COLORS = ["#337fa4", "#c47843", "#32877c", "#7564a2"]
INK = "#22313b"
GRID = "#dce5e9"
FUSION_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8.1, "axes.titlesize": 8.7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK,
    "ytick.color": INK, "pdf.fonttype": 42, "svg.fonttype": "none",
}
COMPARISON_GROUPS = [
    ("Interaction controls", ["Interaction concatenation", "No paths / controller"]),
    ("Aggregation controls", [
        "Uniform temporal weights", "Equal branch weights", "Fixed Anchor mixing",
        "Static temporal weights", "Static branch weights", "Static temporal and branch weights",
        "No Anchor, trained from scratch",
    ]),
]
ROW_NAMES = {
    "Interaction concatenation": "Interaction-concatenation replacement",
    "Static temporal weights": "Learned static temporal weights",
    "Static branch weights": "Learned static branch weights",
    "Static temporal and branch weights": "Learned static weights: both",
    "No paths / controller": "w/o directional paths/controller",
    "No Anchor, trained from scratch": "w/o Anchor (retrained)",
}


def csv_rows(name, supplementary=HERE / "supplementary"):
    with (supplementary / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def manuscript_accuracy(supplementary=HERE / "supplementary"):
    rows = csv_rows("figure3_subject_accuracy.csv", supplementary)
    ids = sorted({row["participant_id"] for row in rows}, key=lambda value: int(value.removeprefix("P")))
    by_method = {}
    for row in rows:
        series = by_method.setdefault(row["method"], {})
        series[row["participant_id"]] = float(row["accuracy_pct"])
    if len(ids) != 12 or len(rows) != 216 or any(set(series) != set(ids) for series in by_method.values()):
        raise ValueError("Incomplete or duplicated participant accuracies.")
    return {method: np.array([series[key] for key in ids]) for method, series in by_method.items()}


def load_outer_weights(results, accuracy):
    run = results / "01_training_validation" / "full_and_ablations"
    cached = {name: [] for name in (
        "branch", "temporal", "expert", "mix", "correct", "participant", "trial_index", "block",
    )}
    for n in range(1, 13):
        model = run / f"sub{n:02d}" / FULL
        with np.load(model / "oof_predictions.npz", allow_pickle=False) as final:
            labels = final["y"]
            predictions = final["prediction"]
            blocks = final["block"]
            probability = final["probability"]
            np.testing.assert_array_equal(final["covered"], np.ones(150, dtype=bool))
        if not np.isclose(100 * np.mean(predictions == labels), accuracy["CAMBER"][n - 1], atol=1e-5):
            raise ValueError(f"P{n:02d}: predictions do not reproduce manuscript accuracy.")
        seen = []
        for fold in range(5):
            file = model / f"fold_{fold}" / "outer" / "predictions.npz"
            with np.load(file, allow_pickle=False) as outer:
                indices = outer["indices"]
                if indices.shape != (30,) or np.unique(blocks[indices]).size != 1:
                    raise ValueError(f"{file}: expected one held-out block of 30 trials.")
                seen.extend(indices)
                np.testing.assert_array_equal(outer["y"], labels[indices])
                np.testing.assert_array_equal(outer["prediction"], predictions[indices])
                np.testing.assert_allclose(outer["probability"], probability[indices], atol=1e-7)
                branch = outer["branch_weights"].astype(float)
                temporal = outer["local_weights"].astype(float)
                expert = outer["interaction_weights"].astype(float)
                mix = outer["mix_weight"].astype(float).reshape(-1)
            if (branch.shape, temporal.shape, expert.shape, mix.shape) != ((30, 4), (30, 8, 4), (30, 8, 2), (30,)):
                raise ValueError(f"{file}: unexpected weight shapes.")
            np.testing.assert_allclose(branch.sum(axis=1), 1, atol=1e-6)
            np.testing.assert_allclose(temporal.sum(axis=1), 8, atol=1e-5)
            np.testing.assert_allclose(expert.sum(axis=2), 1, atol=1e-6)
            if not (np.isfinite(mix).all() and np.all((mix >= 0.019999) & (mix <= 0.980001))):
                raise ValueError(f"{file}: invalid mixture coefficients.")
            cached["branch"].append(branch)
            cached["temporal"].append(temporal / temporal.sum(axis=1, keepdims=True))
            cached["expert"].append(expert)
            cached["mix"].append(mix)
            cached["correct"].append(predictions[indices] == labels[indices])
            cached["participant"].append(np.full(30, n - 1))
            cached["trial_index"].append(indices)
            cached["block"].append(blocks[indices])
        np.testing.assert_array_equal(np.sort(seen), np.arange(150))
    return {name: np.concatenate(blocks) for name, blocks in cached.items()}


def polish(ax, grid_axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#7a8991")
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, stem, formats=("pdf", "png"), output=HERE / "figures"):
    for ext in formats:
        fig.savefig(output / f"{stem}.{ext}", dpi=320, facecolor="white",
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def performance(accuracy, output=HERE / "figures"):
    entries = {
        row["method"]: row for row in csv_rows("figure3_summary.csv", output.parent / "supplementary")
    }
    fig, ax = plt.subplots(figsize=(7.45, 3.65))
    fig.subplots_adjust(left=0.36, right=0.967, top=0.89, bottom=0.14)
    reference = accuracy["CAMBER"]
    all_deltas = np.concatenate([reference - accuracy[name] for _, names in COMPARISON_GROUPS for name in names])
    low = 5 * np.floor(all_deltas.min() / 5)
    high = 5 * np.ceil(all_deltas.max() / 5)
    ax.set(xlim=(low, high), xlabel="CAMBER − comparator (pp)")
    ax.xaxis.set_major_locator(MultipleLocator(5))
    polish(ax)
    ax.axvline(0, color=INK, lw=0.95, ls=(0, (4, 3)), zorder=2)
    rows, labels = [], []
    y = 0
    for (heading, methods), color in zip(COMPARISON_GROUPS, COLORS[2:]):
        ax.axhspan(y - 0.47, y + len(methods) + 0.48, color=color, alpha=0.079, lw=0, zorder=0)
        rows.append(y)
        labels.append(heading)
        for method in methods:
            y += 1
            rows.append(y)
            labels.append(ROW_NAMES.get(method, method))
            delta = reference - accuracy[method]
            stats = entries[method]
            mean, lo, hi = [float(stats[key]) for key in (
                "mean_paired_advantage_pp", "paired_ci95_low_pp", "paired_ci95_high_pp",
            )]
            np.testing.assert_allclose(delta.mean(), mean, atol=1e-5, rtol=0)
            ax.scatter(delta, np.full(delta.size, y), s=15, edgecolor="#72838b",
                       facecolor="none", alpha=0.8, linewidth=0.65, zorder=3)
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt="D",
                        ms=4.2, lw=1.3, capsize=2.1, color=color, zorder=4)
        y += 1.25
    ax.set_yticks(rows, labels)
    group_names = {heading for heading, _ in COMPARISON_GROUPS}
    for tick in ax.get_yticklabels():
        if tick.get_text() in group_names:
            tick.set_fontweight("bold")
    ax.set_ylim(y - 0.65, -0.55)
    ax.tick_params(axis="y", length=2, color="#7a8991")
    handles = [
        Line2D([], [], ls="none", marker="o", mfc="none", mec="#72838b", ms=4.4, label="Participant"),
        Line2D([], [], color=INK, marker="D", ms=4.1, label="Mean and 95% bootstrap CI"),
        Line2D([], [], color=INK, lw=0.95, ls="--", label="Zero difference"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, columnspacing=1.4)
    save(fig, "figure_3_performance", ("pdf", "png", "svg"), output)


def individual(accuracy):
    eegnet = accuracy["Broad feature fusion"]
    matched = accuracy["Interaction concatenation"]
    camber = accuracy["CAMBER"]
    data = np.vstack([eegnet, matched, camber])
    fig, ax = plt.subplots(figsize=(7.45, 3.15))
    fig.subplots_adjust(left=0.105, right=0.967, top=0.86, bottom=0.16)
    y = np.arange(len(PARTICIPANTS))
    ax.hlines(y, data.min(axis=0), data.max(axis=0), color="#aab9c0", lw=1, zorder=2)
    tied = np.isclose(camber, matched, atol=1e-5, rtol=0)
    for x, color, marker, label, offset in zip(
        data, ["#c47843", "#32877c", "#264a70"], ["o", "s", "D"],
        ["Broadband EEGNet feature fusion", "Interaction concatenation", "CAMBER"], [0, -0.16, 0.16],
    ):
        ax.scatter(x, y + tied * offset, s=27, color=color, marker=marker, label=label,
                   ec="white", lw=0.55, zorder=3)
    ax.set(yticks=y, yticklabels=PARTICIPANTS, ylim=(11.6, -0.6),
           xlabel="Held-out-block accuracy (%)", xlim=(45, 95))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    polish(ax)
    fig.legend(loc="upper center", ncol=3, frameon=False, columnspacing=1.1)
    save(fig, "figure_participant_accuracy")
    return {"gain_eegnet": [float(v) for v in camber - eegnet],
            "gain_matched": [float(v) for v in camber - matched]}


def render_branch_trial_map(winners, participant, trial_index):
    trial_count = int(trial_index.max()) + 1
    winner_by_trial = np.empty((len(PARTICIPANTS), trial_count), dtype=int)
    winner_by_trial[participant, trial_index] = winners
    fig, ax = plt.subplots(figsize=(7.45, 3.2))
    fig.subplots_adjust(left=0.083, right=0.978, top=0.84, bottom=0.18)
    ax.imshow(winner_by_trial, aspect="auto", interpolation="nearest", cmap=ListedColormap(COLORS),
              vmin=-0.5, vmax=3.5, extent=(0.5, trial_count + 0.5, len(PARTICIPANTS) + 0.5, 0.5))
    for row in np.arange(1.5, len(PARTICIPANTS), 1):
        ax.axhline(row, color="white", linewidth=0.4, alpha=0.85)
    ax.set(xlabel="Archived trial index", xticks=[1, 30, 60, 90, 120, 150],
           yticks=np.arange(1, len(PARTICIPANTS) + 1), yticklabels=PARTICIPANTS)
    ax.tick_params(axis="both", length=2)
    ax.legend(handles=[Patch(facecolor=color, label=label) for color, label in zip(COLORS, BRANCHES)],
              ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(-0.013, 1.01),
              fontsize=8, columnspacing=1.15, handlelength=1.05)
    save(fig, "figure_dominant_branch_trials", ("pdf",))


def mechanism(data):
    branch, temporal, expert, mix, correct, participant, trial_index, block = (
        data[name] for name in ("branch", "temporal", "expert", "mix", "correct", "participant",
                                "trial_index", "block")
    )
    rng = np.arange(len(BRANCHES))
    # Use all outer-test trials. The temporal coefficients already sum to one per branch.
    winners = branch.argmax(axis=1)
    # Both orientations of each distinct same-block pair contribute to the row conditionals.
    pair_counts = np.zeros((len(rng), len(rng)), dtype=int)
    for p, recorded_block in np.unique(np.column_stack((participant, block)), axis=0):
        in_block = (participant == p) & (block == recorded_block)
        counts = np.bincount(winners[in_block], minlength=len(rng))
        if counts.sum() != 30:
            raise ValueError("Expected 30 held-out trials for each participant and block.")
        pair_counts += np.outer(counts, counts) - np.diag(counts)
    pair_pct = 100 * pair_counts / pair_counts.sum(axis=1, keepdims=True)
    distinct_pairs = int(pair_counts.sum() // 2)
    different_pairs = int((pair_counts.sum() - np.trace(pair_counts)) // 2)
    render_branch_trial_map(winners, participant, trial_index)
    branch_peak = 100 * branch.max(axis=1)
    temporal_mean = 100 * temporal.mean(axis=0).T
    temporal_peak = 100 * np.median(temporal.max(axis=1), axis=0)
    product = expert[:, :, 0]
    product_win_count = (product > 0.5).sum(axis=1)
    product_wins = np.bincount(product_win_count, minlength=product.shape[1] + 1)
    both_lead = np.sum(np.any(product > 0.5, axis=1) & np.any(product < 0.5, axis=1))
    low_mix = mix < 0.5
    mix_groups = {
        name: {"trials": int(mask.sum()), "correct": int(correct[mask].sum()),
               "accuracy_pct": float(100 * correct[mask].mean())}
        for name, mask in [("below_half", low_mix), ("at_least_half", ~low_mix)]
    }

    blue, orange = "#264a70", "#c47843"
    fig = plt.figure(figsize=(8.5, 5.7))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.23], left=0.09, right=0.975,
                           bottom=0.092, top=0.845, wspace=0.34, hspace=0.57)
    left = grid[0, 0].subgridspec(1, 2, width_ratios=[4.9, 0.86], wspace=0.13)
    right = grid[0, 1].subgridspec(1, 4, width_ratios=[7.5, 0.28, 1.25, 3.05], wspace=0.085)
    a = fig.add_subplot(left[0, 0])
    a_peak = fig.add_subplot(left[0, 1])
    b = fig.add_subplot(right[0, 0])
    cbar = fig.add_subplot(right[0, 1])
    b_peak = fig.add_subplot(right[0, 3], sharey=b)
    c = fig.add_subplot(grid[1, :])

    for ax, title in [(a, "(a) Dominant branches within blocks"), (b, "(b) Temporal weighting"),
                      (c, "(c) Expert weighting within trials")]:
        ax.text(0, 1.30 if ax in (a, b) else 1.21, title, transform=ax.transAxes,
                fontsize=10.1, fontweight="bold", ha="left", va="bottom")

    pair_cmap = LinearSegmentedColormap.from_list("branch_pair_gray_teal", ["#F2F6F5", "#5E8C88"])
    a.imshow(pair_pct, aspect="auto", cmap=pair_cmap, vmin=20, vmax=30)
    branches_short = ["EEG", "MEG", "Paired", "Bidir."]
    a.set(xlabel="Dominant branch of other trial", ylabel="Dominant branch of reference trial",
          xticks=rng, xticklabels=branches_short, yticks=rng, yticklabels=branches_short)
    a.tick_params(axis="both", labelsize=8.5, length=2)
    for axis_labels in (a.get_xticklabels(), a.get_yticklabels()):
        for label, color in zip(axis_labels, COLORS):
            label.set_color(color)
            label.set_fontweight("semibold")
    for row, col in np.ndindex(pair_pct.shape):
        a.text(col, row, f"{pair_pct[row, col]:.1f}%", ha="center", va="center", fontsize=9,
               color=INK)
    for diagonal in rng:
        a.add_patch(Rectangle((diagonal - 0.5, diagonal - 0.5), 1, 1,
                              fill=False, edgecolor="#64748B", linewidth=0.75,
                              linestyle=(0, (2.5, 2))))
    a.text(0, 1.035, f"Different branches in {100 * different_pairs / distinct_pairs:.1f}% of pairs",
           transform=a.transAxes, ha="left", va="bottom", fontsize=8.3, color=INK)
    peak_edge, peak_median = "#64748B", "#1E293B"
    a_peak.boxplot(branch_peak, whis=(5, 95), showfliers=False, widths=0.48, patch_artist=True,
                   boxprops={"facecolor": to_rgba("#94A3B8", 0.35), "edgecolor": peak_edge},
                   medianprops={"color": peak_median, "linewidth": 1.65},
                   whiskerprops={"color": peak_edge}, capprops={"color": peak_edge})
    peak_floor = max(0, min(95, 5 * np.floor(np.quantile(branch_peak, 0.05) / 5)))
    a_peak.set(xlim=(0.36, 1.64), xticks=[1], xticklabels=["Peak"],
               ylim=(peak_floor, 100), yticks=[peak_floor, 100])
    a_peak.yaxis.tick_right()
    a_peak.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a_peak.tick_params(axis="y", labelsize=6.8, length=2, pad=1.4)
    a_peak.tick_params(axis="x", length=0)
    for edge in ("top", "left"):
        a_peak.spines[edge].set_visible(False)
    a_peak.spines["bottom"].set_color("#7a8991")
    a_peak.spines["right"].set_color("#7a8991")
    a_peak.text(0.5, 1.085, f"{np.median(branch_peak):.1f}%",
                color=peak_median, fontweight="bold", fontsize=8.4,
                transform=a_peak.transAxes, ha="center", va="bottom")
    a_peak.text(0.5, 1.015, "median", color=INK, fontsize=7.2,
                transform=a_peak.transAxes, ha="center", va="bottom")

    heat = b.imshow(temporal_mean, aspect="auto", cmap="RdBu_r", vmin=10, vmax=15)
    b.set(xticks=np.arange(8), xticklabels=np.arange(1, 9),
          xlabel="Window (0.5 s each)", yticks=rng,
          yticklabels=["EEG", "MEG", "Paired", "Bidirectional"])
    b.set_title("Mean weight by window (%)", loc="left", fontsize=8.4, pad=6)
    for row, col in np.ndindex(4, 8):
        b.text(col, row, f"{temporal_mean[row, col]:.1f}", ha="center", va="center", fontsize=7.7, color=INK)
    cb = fig.colorbar(heat, cax=cbar, ticks=[10, 12.5, 15])
    cb.ax.tick_params(labelsize=7.3, length=2)
    b_peak.barh(rng, temporal_peak, height=0.54, color=COLORS, alpha=0.85)
    b_peak.axvline(12.5, color="#5c6c75", ls=(0, (3, 2)), lw=0.85)
    b_peak.set(xlim=(0, 50), xticks=[0, 20, 40], xlabel="Weight (%)")
    b_peak.set_title("Median peak", loc="left", fontsize=8.4, pad=6)
    b_peak.tick_params(axis="y", left=False, labelleft=False)
    b_peak.tick_params(axis="x", labelsize=7.3, length=2)
    polish(b_peak)
    for row, value in enumerate(temporal_peak):
        b_peak.text(value + 0.65, row, f"{value:.1f}", ha="left", va="center", fontsize=7.4)

    window_numbers = np.arange(len(product_wins))
    percent = 100 * product_wins / len(product)
    c.bar(window_numbers, percent, width=0.76,
          color=["#7297ad"] + [blue] * (len(window_numbers) - 2) + [orange],
          alpha=0.86, zorder=3)
    c.text(0, 1.04, f"Both experts led in {both_lead:,}/{len(product):,} trials ({100 * both_lead / len(product):.1f}%)",
           transform=c.transAxes, ha="left", va="bottom", fontsize=8.3, color=INK)
    for label_x, label_y in zip(window_numbers, percent):
        c.text(label_x, label_y + 0.75, f"{label_y:.1f}", ha="center", va="bottom", fontsize=7.7)
    c.set(ylabel="Trials (%)", xlabel="Windows led by product expert (of 8)",
          xticks=window_numbers, xlim=(-0.6, window_numbers[-1] + 0.6),
          ylim=(0, max(35, percent.max() + 4)))
    polish(c, "y")

    save(fig, "figure_adaptive_weights")
    return {
        "branch_mean_pct": (100 * branch.mean(axis=0)).tolist(),
        "branch_winner_pct": (100 * np.bincount(winners, minlength=4) / len(mix)).tolist(),
        "branch_median_peak_pct": float(np.median(branch_peak)),
        "branch_peak_p05_p95_pct": np.quantile(branch_peak, [0.05, 0.95]).tolist(),
        "min_distinct_winners_per_participant": int(min(
            np.unique(winners[participant == p]).size for p in range(len(PARTICIPANTS))
        )),
        "within_block_branch_pair_pct_by_reference": pair_pct.tolist(),
        "within_block_pairs_total": distinct_pairs,
        "within_block_pairs_different": different_pairs,
        "temporal_mean_pct": temporal_mean.tolist(),
        "temporal_within_trial_median_peak_pct": temporal_peak.tolist(),
        "expert_product_quantiles": np.quantile(product, [0.25, 0.5, 0.75]).tolist(),
        "expert_product_leading_windows_per_trial_counts": product_wins.tolist(),
        "expert_both_lead_n_trials": int(both_lead),
        "expert_equal_weight_n_windows": int(np.sum(product == 0.5)),
        "expert_product_outer_quartiles_pct": {
            "below_0_25": float(100 * np.mean(product < 0.25)),
            "at_least_0_75": float(100 * np.mean(product >= 0.75)),
        },
        "mix_groups": mix_groups,
        "mix_quantiles": {
            label: np.quantile(mix[correct == flag], [0.25, 0.5, 0.75]).tolist()
            for flag, label in [(True, "correct"), (False, "incorrect")]
        },
        "n_correct": int(correct.sum()), "n_incorrect": int((~correct).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE.parent / "results")
    parser.add_argument("--summary", type=Path, default=HERE / "review" / "fusion_figure_values.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights-only", action="store_true", help="Update Fig. 7 without regenerating Figs. 4 and 5.")
    mode.add_argument("--performance-only", action="store_true", help="Update Fig. 5 (nine internal controls) from the manuscript accuracy tables.")
    args = parser.parse_args()
    plt.rcParams.update(FUSION_STYLE)
    accuracy = manuscript_accuracy()
    if args.performance_only:
        performance(accuracy)
        return
    weights = load_outer_weights(args.results, accuracy)
    summary = mechanism(weights)
    if not args.weights_only:
        performance(accuracy)
        summary.update(individual(accuracy))
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
