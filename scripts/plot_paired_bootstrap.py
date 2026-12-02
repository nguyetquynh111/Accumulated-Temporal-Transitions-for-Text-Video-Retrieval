"""Plot transition-model minus states-only Recall@1 from the report pipeline's saved bootstrap JSON."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {
    "full": "Full retrieval",
    "hard_negative": "Hard negatives",
    "action_contrast": "Action contrast",
}


def load_results(input_path):
    data = json.loads(input_path.read_text(encoding="utf-8"))
    seeds = data["seeds"]
    if seeds != [42, 43, 44]:
        raise ValueError(f"Expected training seeds 42, 43, 44; got {seeds}")
    groups = {}
    for setting, label in SETTINGS.items():
        bootstrap = data["settings"][setting]["recall@1"]["bootstrap"]
        rows = []
        for seed in seeds:
            result = bootstrap[str(seed)]
            delta = float(result["difference"])
            low, high = map(float, result["ci95"])
            if not all(map(math.isfinite, (delta, low, high))) or not low <= delta <= high:
                raise ValueError(f"Invalid confidence interval: {setting}, seed {seed}")
            if result["num_queries"] <= 0:
                raise ValueError(f"No paired queries: {setting}, seed {seed}")
            rows.append((delta, low, high))
            print(f"{label:16s} Seed {seed}: {delta:+.4f} [{low:+.4f}, {high:+.4f}] pp"
                  f" (n={result['num_queries']})")
        groups[label] = rows
    print(f"Bootstrap resamples: {data['bootstrap_samples']}")
    print(f"Bootstrap RNG seed: {data['bootstrap_seed']}")
    return seeds, groups


def make_plot(seeds, groups, figsize, fontsize, left, slide=False):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": fontsize,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False}):
        fig, ax = plt.subplots(figsize=figsize)
        positions, labels = [], []
        ax.axvline(0, linestyle="--", linewidth=1, color="0.35", zorder=1)
        for i, (setting, rows) in enumerate(groups.items()):
            header = 11 - 4 * i
            positions.append(header)
            labels.append(setting)
            for j, (seed, (delta, low, high)) in enumerate(zip(seeds, rows)):
                y = header - j - 1
                positions.append(y)
                labels.append(f"Seed {seed}")
                ax.errorbar(delta, y, xerr=[[delta - low], [high - delta]],
                            fmt="o", markersize=7 if slide else 4.3,
                            capsize=4 if slide else 2.6,
                            elinewidth=2 if slide else 1.2, color="C0", zorder=3)
        ax.set_yticks(positions, labels)
        for label in ax.get_yticklabels()[::4]:
            label.set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_ylim(-0.6, 11.65)
        lows = [low for rows in groups.values() for _, low, _ in rows]
        highs = [high for rows in groups.values() for _, _, high in rows]
        if min(lows) >= -1.15 and max(highs) <= 6.55:
            ax.set_xlim(-1.15, 6.55)
            ax.set_xticks(range(-1, 7))
        else:
            xmin, xmax = min(0, min(lows)), max(0, max(highs))
            pad = max(0.2, (xmax - xmin) * 0.05)
            ax.set_xlim(xmin - pad, xmax + pad)
        ax.set_xlabel("Recall@1 gain over states only (pp)")
        ax.grid(axis="x", alpha=0.18, linewidth=0.6)
        ax.set_axisbelow(True)
        fig.subplots_adjust(left=left, right=0.975, bottom=0.15, top=0.97)
        return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "outputs/results/transition_vs_state_only_paired_bootstrap.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/figures")
    args = parser.parse_args()

    seeds, groups = load_results(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paper = make_plot(seeds, groups, (3.45, 3.55), 8, 0.34)
    paper.savefig(args.output_dir / "paired_bootstrap_recall_at_1.pdf")
    paper.savefig(args.output_dir / "paired_bootstrap_recall_at_1.png", dpi=600)
    plt.close(paper)
    slide = make_plot(seeds, groups, (8, 4.8), 14, 0.26, slide=True)
    slide.savefig(args.output_dir / "paired_bootstrap_recall_at_1_slide.png", dpi=300)
    plt.close(slide)
    print(f"Saved three figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
