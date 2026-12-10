"""Rebuild the three compact manuscript figures from archived numerical results.

python plot_added_figures.py --results E:/EEG_MEG_Final/results
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, TEAL, PURPLE = "#3B6E8C", "#C87D55", "#4A8B7C", "#6C5B8B"
INK, GRAY, GRID = "#22313b", "#89949b", "#e1e7eb"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def polish(ax, axis="x"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRAY)
    ax.tick_params(length=2.5, color=GRAY)
    ax.grid(axis=axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def save(fig, stem, output, *, pad_inches=0.08, bbox_inches="tight"):
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{stem}.{ext}", dpi=320, facecolor="white",
                    bbox_inches=bbox_inches, pad_inches=pad_inches)
    plt.close(fig)


def absolute_accuracy(results, output):
    """Fig. 4: matched rows of absolute accuracy and paired external-benchmark gains."""
    main_rows = read_csv(HERE / "supplementary/figure3_subject_accuracy.csv")
    additional_rows = read_csv(HERE / "supplementary/additional_participant_accuracy.csv")
    main_summary = json.loads((results / "09_summary/method_summary.json").read_text())["methods"]
    paired_summary = {r["method"]: r for r in read_csv(HERE / "supplementary/figure3_summary.csv")}
    additional_summary = {r["method"]: r for r in json.loads(
        (HERE / "supplementary/additional_summary.json").read_text())["results"]}

    def series(rows, method, id_key):
        selected = [r for r in rows if r["method"] == method]
        ids = [int(r[id_key].removeprefix("P")) for r in selected]
        ids = [i - 29100 if i >= 29100 else i for i in ids]
        assert len(ids) == 12 and sorted(ids) == list(range(1, 13))
        return np.array([float(r["accuracy_pct"]) for _, r in sorted(zip(ids, selected))])

    reference = series(main_rows, "CAMBER", "participant_id")
    np.testing.assert_allclose(reference, series(additional_rows, "CAMBER", "participant"), atol=1e-5, rtol=0)
    specs = [
        ("Broadband EEGNet: EEG", "Broad EEG", "Broad_EEGNet_EEG", BLUE),
        ("Broadband EEGNet: MEG", "Broad MEG", "Broad_EEGNet_MEG", BLUE),
        ("FBCSP-LDA: EEG", "fbcsp_eeg", None, BLUE),
        ("FBCSP-LDA: MEG", "fbcsp_meg", None, BLUE),
        ("Broadband EEGNet feature fusion", "Broad feature fusion", "Broad_EEGNet_concat", ORANGE),
        ("Bimodal FBCSP-LDA fusion", "fbcsp", None, ORANGE),
        ("Cross-modal Transformer", "transformer", None, ORANGE),
        ("CAMBER", "CAMBER", "Full", TEAL),
    ]
    positions = np.array([0.6, 1.6, 2.6, 3.6, 5.7, 6.7, 7.7, 9.7])
    jitter = np.array([-0.16, 0.08, -0.04, 0.16, -0.12, 0.04, 0.12, -0.08, 0.0, -0.18, 0.18, 0.02])
    fig = plt.figure(figsize=(9.8, 4.35))
    left = fig.add_axes([0.31, 0.16, 0.255, 0.68])
    right = fig.add_axes([0.675, 0.16, 0.245, 0.68], sharey=left)
    for ax in (left, right):
        for low, high, title, color in [
            (-0.7, 4.1, "Unimodal decoding", BLUE),
            (4.5, 8.2, "Conventional & attention fusion", ORANGE),
            (8.6, 10.2, "Proposed model", TEAL),
        ]:
            ax.axhspan(low, high, color=color, alpha=0.065, lw=0)
            if ax is left:
                ax.text(0.02, low + 0.16, title, transform=ax.get_yaxis_transform(),
                        fontsize=10.0, color=color, va="top", fontweight="bold")
        polish(ax)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    audit = []
    for y, (label, key, summary_key, color) in zip(positions, specs):
        values = series(main_rows, key, "participant_id") if summary_key else series(additional_rows, key, "participant")
        if summary_key:
            stats = main_summary[summary_key]
            mean, ci = stats["mean_subject_accuracy_percent"], stats["accuracy_ci95_percent"]
        else:
            stats = additional_summary[key]
            mean, ci = stats["mean_accuracy_pct"], stats["accuracy_ci95"]
        np.testing.assert_allclose(values.mean(), mean, atol=1e-5, rtol=0)
        assert np.all((values >= 45) & (values <= 100))
        left.scatter(values, y + jitter, s=20, facecolors="none", edgecolors=GRAY, lw=0.75, zorder=3)
        left.plot(ci, [y, y], color=color, lw=1.8, solid_capstyle="round", zorder=4)
        left.scatter([mean], [y], s=34, marker="D", color=color, edgecolors="white", lw=0.4, zorder=5)
        left.text(1.025, y, f"{mean:.2f}%", transform=left.get_yaxis_transform(),
                  ha="left", va="center", fontsize=10, color=color,
                  fontweight="bold" if key == "CAMBER" else "normal")
        record = {"model": label, "participants": list(range(1, 13)), "values": values.tolist(),
                  "mean": mean, "ci95": ci}
        if key == "CAMBER":
            right.text(0.5, y, "Reference", transform=right.get_yaxis_transform(),
                       ha="center", va="center", color=TEAL, fontsize=10, fontweight="bold")
        else:
            delta = reference - values
            if summary_key:
                stats = paired_summary[key]
                gain = float(stats["mean_paired_advantage_pp"])
                gain_ci = [float(stats["paired_ci95_low_pp"]), float(stats["paired_ci95_high_pp"])]
            else:
                gain, gain_ci = stats["mean_delta_pp"], stats["paired_ci95_pp"]
            np.testing.assert_allclose(delta.mean(), gain, atol=1e-5, rtol=0)
            assert np.all((delta >= -1) & (delta <= 28))
            right.scatter(delta, y + jitter, s=20, facecolors="none", edgecolors=GRAY, lw=0.75, zorder=3)
            right.plot(gain_ci, [y, y], color=color, lw=1.8, solid_capstyle="round", zorder=4)
            right.scatter([gain], [y], s=34, marker="D", color=color, edgecolors="white", lw=0.4, zorder=5)
            right.text(1.025, y, f"+{gain:.2f}", transform=right.get_yaxis_transform(),
                       ha="left", va="center", fontsize=10, color=color)
            record.update(paired_differences=delta.tolist(),mean_paired_advantage_pp=gain,paired_ci95=gain_ci)
        audit.append(record)
    left.set(yticks=positions, yticklabels=[r[0] for r in specs], ylim=(10.35, -0.75),
             xlim=(45, 100), xticks=[50, 60, 70, 80, 90, 100])
    left.set_xlabel("Held-out-block accuracy (%)", fontsize=10)
    left.tick_params(axis="y", pad=7, labelsize=10)
    left.get_yticklabels()[-1].set_fontweight("bold")
    right.set(xlim=(-1, 28), xticks=[0, 5, 10, 15, 20, 25])
    right.set_xlabel("CAMBER \u2212 benchmark (pp)", fontsize=10)
    right.tick_params(axis="y", labelleft=False)
    right.axvline(0, color=GRAY, ls="--", lw=0.9, zorder=2)
    for ax, title in [(left, "(a) Absolute accuracy"), (right, "(b) Paired difference")]:
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=12)
    handles = [Line2D([], [], ls="none", marker="o", mfc="none", mec=GRAY, ms=4.5, label="Participant"),
               Line2D([], [], color=BLUE, marker="D", ms=4.5, lw=1.5, label="Mean and 95% bootstrap CI")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.63, 1.025), ncol=2,
               frameon=False, fontsize=10, handlelength=2.0)
    save(fig, "figure_absolute_accuracy", output, pad_inches=0.12)
    return audit


def compact_confusion(results, output):
    base = results / "01_training_validation/full_and_ablations"
    broad = results / "02_model_comparison/eegnet_broad"
    variants = ["hierarchical_pair_anchor_v25_full", "hierarchical_pair_anchor_v25_fixed_branch_gate"]
    matrices = [np.zeros((3, 3), dtype=int) for _ in range(3)]
    for subject in range(1, 13):
        reference = None
        for k, variant in enumerate(variants + [None]):
            path = ((base / f"sub{subject:02d}" / variant) if variant else (broad / f"sub{subject:02d}")) / "oof_predictions.npz"
            with np.load(path, allow_pickle=False) as data:
                y, blocks = data["y"], data["block"]
                pred = data["prediction" if variant else "eegnet_feature_concat_prediction"]
                prob = data["probability" if variant else "eegnet_feature_concat"]
                coverage = data["covered" if variant else "test_coverage"]
                assert y.shape == pred.shape == (150,) and np.all(coverage == 1)
                np.testing.assert_array_equal(np.bincount(y, minlength=3), [50, 50, 50])
                np.testing.assert_array_equal(prob.argmax(1), pred)
                if reference is None:
                    reference = (y.copy(), blocks.copy())
                else:
                    np.testing.assert_array_equal(y, reference[0])
                    np.testing.assert_array_equal(blocks, reference[1])
                np.add.at(matrices[k], (y, pred), 1)
    for matrix, expected in zip(matrices, [76.3888888889, 70.1666666667, 60.7222222222]):
        np.testing.assert_array_equal(matrix.sum(1), [600] * 3)
        np.testing.assert_allclose(100 * np.trace(matrix) / 1800, expected, atol=1e-7)
    fig = plt.figure(figsize=(7.2, 2.3))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.045],
                            left=0.19, right=0.94, top=0.80, bottom=0.25, wspace=0.22)
    titles = ["(a) CAMBER", "(b) Equal branch weights", "(c) Broad EEGNet fusion"]
    xlabels = ["Left\nhand (0)", "Right\nhand (1)", "Both\nfeet (2)"]
    for k, (matrix, title) in enumerate(zip(matrices, titles)):
        ax = fig.add_subplot(grid[0, k])
        percent = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        im = ax.imshow(percent, vmin=0, vmax=100, cmap="Blues", aspect="equal")
        ax.set_xticks(range(3), xlabels, fontsize=6.8)
        ax.set_yticks(range(3), ["Left-hand (0)", "Right-hand (1)", "Both-feet (2)"] if k == 0 else [""] * 3, fontsize=6.8)
        if k == 0:
            ax.set_ylabel("True class", fontsize=8, labelpad=9)
        ax.set_title(title, fontsize=8.1, fontweight="bold", pad=7)
        ax.tick_params(length=0)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", lw=0.8)
        ax.tick_params(which="minor", length=0)
        for row, col in np.ndindex(3, 3):
            ax.text(col, row, f"{percent[row, col]:.1f}%", ha="center", va="center", fontsize=7.6,
                    color="white" if percent[row, col] >= 50 else INK,
                    fontweight="bold" if row == col else "normal")
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(grid[0, 3]), ticks=[0, 50, 100])
    cb.ax.tick_params(labelsize=6.8, length=2)
    cb.set_label("Within true class (%)", fontsize=7.0, labelpad=3)
    fig.text(0.56, 0.065, "Predicted class", ha="center", va="bottom", fontsize=8)
    save(fig, "figure_compact_confusion", output, pad_inches=0.16)
    return [m.tolist() for m in matrices]


def frozen_interventions(output):
    source = (HERE / "sections/03_results.tex").read_text(encoding="utf-8")
    table = source.split("% BEGIN_TABLE: interventions")[1].split("% END_TABLE: interventions")[0]
    data = []
    for match in re.finditer(r"^(.+?) & ([\d.]+) & ([\d.]+) & ([\d.]+) \\\\", table, re.M):
        name, accuracy, decrease, ce = match.groups()
        data.append({"name": name, "accuracy": float(accuracy), "decrease": float(decrease), "ce": float(ce)})
    assert len(data) == 9
    reference = next(r for r in data if r["name"] == "Unmodified prediction")
    assert reference["ce"] == 0.9155 and reference["accuracy"] == 76.39
    rows = sorted([r for r in data if r is not reference], key=lambda r: -r["decrease"])
    colors = [TEAL if r["name"] == "Joint realignment control" else ORANGE if "reassignment" in r["name"] or r["name"].startswith("Selection and") else BLUE for r in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1], "wspace": 0.27})
    fig.subplots_adjust(left=0.226, right=0.811, top=0.77, bottom=0.16)
    axes[0].barh(y, [r["decrease"] for r in rows], color=colors, height=0.57, alpha=0.88)
    axes[0].axvline(0, color=GRAY, lw=0.9, ls="--", zorder=4)
    axes[0].set(xlim=(-0.4, 16.8), xticks=[0, 5, 10, 15], xlabel="Accuracy decrease (pp)")
    axes[0].set_yticks(y, [r["name"] for r in rows], fontsize=6.8)
    axes[0].invert_yaxis()
    for i, row in enumerate(rows):
        axes[0].text(row["decrease"] + 0.22, i, f"{row['decrease']:.2f}", ha="left", va="center", fontsize=7.0)
    axes[1].barh(y, [r["ce"] - 0.85 for r in rows], left=0.85, color=colors, height=0.57, alpha=0.88)
    axes[1].axvline(reference["ce"], color="#56636c", ls="--", lw=1, zorder=4)
    axes[1].set(xlim=(0.85, 1.55), xticks=[0.85, 1.05, 1.25, 1.45], xlabel="Cross-entropy")
    for i, row in enumerate(rows):
        axes[1].text(row["ce"] + 0.006, i, f"{row['ce']:.4f}", ha="left", va="center", fontsize=6.8)
    axes[1].text(0.02, 1.04, "Unmodified (0.9155)", transform=axes[1].transAxes, fontsize=6.8, color="#56636c")
    for ax, title in zip(axes, ["(a) Accuracy decrease", "(b) Cross-entropy"]):
        ax.set_title(title, loc="left", fontsize=8.6, fontweight="bold", pad=22)
        polish(ax)
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=ORANGE, label="Selection-state reassignment"),
                        Patch(color=BLUE, label="Within-trial permutation"),
                        Patch(color=TEAL, label="Realignment control")],
               loc="upper center", bbox_to_anchor=(0.411, 1.005), ncol=3, frameon=False,
               fontsize=6.9, handlelength=1.0, columnspacing=1.3)
    save(fig, "figure_frozen_interventions", output, bbox_inches=None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("E:/EEG_MEG_Final/results"))
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--accuracy-only", action="store_true", help="Update only Fig. 4.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    audit = {"accuracy": absolute_accuracy(args.results, args.output)}
    if not args.accuracy_only:
        audit.update(confusion_counts=compact_confusion(args.results, args.output),
                     interventions=frozen_interventions(args.output))
    if args.audit:
        args.audit.parent.mkdir(parents=True, exist_ok=True)
        args.audit.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("Rebuilt Fig. 4." if args.accuracy_only else "Rebuilt 3 figures from archived numerical results.")


if __name__ == "__main__":
    main()
