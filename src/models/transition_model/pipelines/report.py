"""Build the paper's result tables and numbers from saved result files (T4.3).

Reads the metrics JSON files and per-query ranks in one or more --result-dir
folders (a file in a later folder replaces the same file in an earlier one) and
writes to --output-dir (default outputs/reports/latex_tables/):

- numbers.tex: \\newcommand macros for every number quoted in the paper text;
- tab_main.tex: full, hard-negative, and action-contrast retrieval of the
  baselines and of the states-only and transition models;
- tab_paired.tex: transition minus states-only Recall@1 per seed with its paired-bootstrap 95% CI;
- tab_bytype.tex: hard-negative pairwise accuracy by negative type;
- tab_overlap.tex: action-contrast pairwise accuracy of the states-only and
  transition models by object overlap of target and negative;
- tab_ablation.tex: every trained variant that has results;
- tab_reverse.tex: sequence models evaluated with states reversed in time;
- sec_errors.tex and tab_errors.tex, only if error_analysis.json exists (T4.1).

The transition vs. states-only confidence intervals come from the shared evaluator
(src.eval.evaluate.paired_bootstrap_recall_at_1, T3.2): one paired bootstrap per
seed, resampling queries paired by query_id. The success criterion of PRD
Section 7 holds when every seed's CI excludes zero on the same side. The result
is also written to transition_vs_state_only_paired_bootstrap.json in the first --result-dir,
and the object-overlap comparison to action_contrast_object_overlap.json and .md there.
Nothing is recomputed from features, and the metrics recomputed from the
per-query ranks are checked against the saved JSON.

    python -m src.models.transition_model.pipelines.report
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from config import OUTPUT_ROOT, RESULT_ROOT, TRAIN_SEEDS
from src.eval.evaluate import paired_bootstrap_recall_at_1


# Config

TRANSITION_RUN = "two_stage_token_reranker"
STATE_ONLY_RUN = "two_stage_token_reranker_state_only"
SETTINGS = ("full", "hard_negative", "action_contrast")
SETTING_NAMES = {"full": "Full", "hard_negative": "Hard neg.", "action_contrast": "Action contrast"}
NEGATIVE_TYPES = ("opposite_action", "same_objects", "other_action")
# Action-contrast negatives by object overlap with the target (train_token_reranker.OVERLAP_TYPES).
OVERLAP_TYPES = (
    ("same_primary_object", "Same primary object", "Primary"),
    ("other_shared_object", "Other shared object", "Shared"),
    ("no_shared_object", "No shared object", "None"),
)
OVERLAP_FILE = "action_contrast_object_overlap"
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 42
CHECK_TOLERANCE = 1e-4
SEED_WORDS = {42: "Fortytwo", 43: "Fortythree", 44: "Fortyfour"}

BASELINES = (
    ("clip_baseline", "CLIP frame averaging"),
    ("vjepa_baseline", "V-JEPA~2, pooled"),
)
TRANSITION_STAGE1_RUN = "ablation_full_transition_without_query_conditioning"
STATE_ONLY_STAGE1_RUN = "ablation_state_only_without_query_conditioning"
# (result stem, label, video input, scorer, stage). Rows without results are left out.
ABLATIONS = (
    ("vjepa_baseline", r"Pooled states (V-JEPA~2)", r"$\bar z$", "--", "1"),
    ("ablation_mean_transition", r"\texttt{mean\_transition}", r"$\overline{\Delta z}$", r"$g$", "1"),
    ("ablation_final_minus_initial", r"\texttt{final\_minus\_initial}", r"$z_T - z_1$", r"$g$", "1"),
    ("ablation_transition_only", r"\texttt{transition\_only}", r"$\Delta z_{1..T-1}$", r"$g$", "1"),
    ("ablation_shuffled_states", r"\texttt{shuffled\_states}", r"$z_{\pi(1..T)}$", r"$g$", "1"),
    ("ablation_no_transition", r"\texttt{no\_transition}", r"$z_{1..T}$", r"$g$", "1"),
    ("transition_model", r"Single-stage", r"$[z_t,\Delta z_t]$", r"$g$", "1"),
    (STATE_ONLY_STAGE1_RUN, r"States only, stage 1", r"$[z_t,0]$", "--", "1"),
    (TRANSITION_STAGE1_RUN, r"States + $\Delta z$, stage 1", r"$[z_t,\Delta z_t]$", "--", "1"),
    (STATE_ONLY_RUN, r"States only", r"$[z_t,0]$", r"token", "2"),
    (TRANSITION_RUN, r"States + $\Delta z$ (ours)", r"$[z_t,\Delta z_t]$", r"token", "2"),
)
# Sequence models evaluated with reversed states; rows without reversed results are left out.
REVERSED = (
    ("ablation_no_transition", r"\texttt{no\_transition}"),
    ("ablation_shuffled_states", r"\texttt{shuffled\_states}"),
    ("ablation_transition_only", r"\texttt{transition\_only}"),
    (STATE_ONLY_STAGE1_RUN, r"States only, stage 1"),
    (TRANSITION_STAGE1_RUN, r"States + $\Delta z$, stage 1"),
    (STATE_ONLY_RUN, "States only"),
    (TRANSITION_RUN, r"States + $\Delta z$ (ours)"),
)
# Macro prefix -> result stem, for the numbers quoted in the text.
MACRO_MODELS = {
    "Transition": TRANSITION_RUN,
    "StateOnly": STATE_ONLY_RUN,
    "Clip": "clip_baseline",
    "Vjepa": "vjepa_baseline",
    "Nt": "ablation_no_transition",
    "Tonly": "ablation_transition_only",
    "Shuf": "ablation_shuffled_states",
    "Single": "transition_model",
    "StageTransition": TRANSITION_STAGE1_RUN,
    "StageStateOnly": STATE_ONLY_STAGE1_RUN,
    "Mean": "ablation_mean_transition",
    "Fmi": "ablation_final_minus_initial",
}
REVERSED_MACRO_MODELS = ("Transition", "StateOnly", "Nt", "Tonly", "Shuf", "StageTransition", "StageStateOnly")
# Error categories of the shared interface (Tickets T4.1) and the models compared.
ERROR_FILE = "error_analysis.json"
ERROR_CATEGORIES = (
    ("correct_objects_wrong_action", "Correct objects, wrong action"),
    ("wrong_temporal_direction", "Wrong temporal direction"),
    ("similar_start_end_different_motion", "Similar start/end, different motion"),
    ("text_ambiguity", "Text ambiguity"),
    ("visual_ambiguity", "Visual ambiguity"),
    ("encoder_failure", "Encoder failure"),
)
ERROR_MODELS = (
    ("clip_baseline", "CLIP"),
    ("vjepa_baseline", "V-JEPA~2"),
    (STATE_ONLY_RUN, "States only"),
    (TRANSITION_RUN, r"States + $\Delta z$"),
)


# Loading

class Results:
    """Result folders; a file in a later folder replaces the same file in an earlier one."""

    def __init__(self, folders):
        self.folders = [Path(f) for f in ([folders] if isinstance(folders, (str, Path)) else folders)]
        if not self.folders:
            raise ValueError("at least one result folder is needed")

    def path(self, name: str) -> Path | None:
        found = [folder / name for folder in self.folders if (folder / name).exists()]
        return found[-1] if found else None

    def runs(self, stem: str, seeds=TRAIN_SEEDS, suffix: str = "") -> list[dict]:
        """Return <stem><suffix>.json, or else <stem>_seed<s><suffix>.json for every seed found."""
        if single := self.path(f"{stem}{suffix}.json"):
            return [load_json(single)]
        return [
            load_json(path)
            for seed in seeds
            if (path := self.path(f"{stem}_seed{seed}{suffix}.json"))
        ]

    def per_query(self, run: str, seed: int) -> list[dict]:
        name = f"per_query_{run}_seed{seed}.jsonl"
        path = self.path(name)
        if path is None:
            raise FileNotFoundError(f"{name} is in none of {self.folders}")
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metric(result: dict, setting: str, name: str, negative_type: str | None = None,
           group: str = "by_negative_type"):
    """Return one metric as a percentage, or None if it was not computed.

    negative_type picks a block of group (by_negative_type or by_object_overlap).
    """
    block = result.get(setting)
    if block and negative_type:
        block = (block.get(group) or {}).get(negative_type)
    value = (block or {}).get(name)
    return None if value is None else 100.0 * value


def mean_std(runs: list[dict], setting: str, name: str, negative_type: str | None = None,
             group: str = "by_negative_type"):
    """Return (mean, sample std or None, number of runs) over the runs that have the metric."""
    values = [v for r in runs if (v := metric(r, setting, name, negative_type, group)) is not None]
    if not values:
        return None, None, 0
    std = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return float(np.mean(values)), std, len(values)


# Paired comparison

def rank_metrics(rows: list[dict], setting: str) -> dict[str, float]:
    """Recall@1 and MRR (percent) over the queries that have a rank in this setting."""
    ranks = np.array([r[f"{setting}_rank"] for r in rows if r.get(f"{setting}_rank") is not None], dtype=float)
    return {"recall@1": 100.0 * float(np.mean(ranks == 1)), "mrr": 100.0 * float(np.mean(1.0 / ranks))}


def paired_comparison(
    results: Results,
    seeds=TRAIN_SEEDS,
    samples: int = BOOTSTRAP_SAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Transition minus states-only per setting: per-seed Recall@1 differences with the shared paired bootstrap.

    Runs with the same seed are paired; each seed gets its own CI. MRR gets
    per-seed differences only, because the shared bootstrap covers Recall@1.
    """
    transition = {s: results.per_query(TRANSITION_RUN, s) for s in seeds}
    state_only = {s: results.per_query(STATE_ONLY_RUN, s) for s in seeds}
    out = {"seeds": list(seeds), "bootstrap_samples": samples, "bootstrap_seed": seed,
           "method": "src.eval.evaluate.paired_bootstrap_recall_at_1, one bootstrap per seed",
           "settings": {}}
    for setting in SETTINGS:
        state_only_metrics = {s: rank_metrics(state_only[s], setting) for s in seeds}
        transition_metrics = {s: rank_metrics(transition[s], setting) for s in seeds}
        recall = {}
        for s in seeds:
            ci = paired_bootstrap_recall_at_1(
                state_only[s], transition[s], rank_key=f"{setting}_rank", n_bootstrap=samples, seed=seed
            )
            recall[str(s)] = {
                "difference": ci["difference_pp"],
                "ci95": [ci["ci_low_pp"], ci["ci_high_pp"]],
                "num_queries": ci["num_queries"],
            }
        lows = [r["ci95"][0] for r in recall.values()]
        highs = [r["ci95"][1] for r in recall.values()]
        block = {"num_queries": recall[str(seeds[0])]["num_queries"]}
        for name in ("recall@1", "mrr"):
            per_seed = {str(s): transition_metrics[s][name] - state_only_metrics[s][name] for s in seeds}
            block[name] = {
                "state_only": float(np.mean([state_only_metrics[s][name] for s in seeds])),
                "transition": float(np.mean([transition_metrics[s][name] for s in seeds])),
                "state_only_per_seed": [state_only_metrics[s][name] for s in seeds],
                "transition_per_seed": [transition_metrics[s][name] for s in seeds],
                "difference": float(np.mean(list(per_seed.values()))),
                "per_seed": per_seed,
            }
        block["recall@1"]["bootstrap"] = recall
        block["recall@1"]["criterion_met"] = bool(min(lows) > 0 or max(highs) < 0)
        out["settings"][setting] = block
    return out


def check_against_saved(results: Results, comparison: dict, seeds=TRAIN_SEEDS) -> None:
    """Fail if a metric recomputed from per-query ranks differs from the saved JSON."""
    for run, key in ((TRANSITION_RUN, "transition_per_seed"), (STATE_ONLY_RUN, "state_only_per_seed")):
        for i, s in enumerate(seeds):
            saved = load_json(results.path(f"{run}_seed{s}.json"))
            for setting, block in comparison["settings"].items():
                for name in ("recall@1", "mrr"):
                    recomputed, expected = block[name][key][i], metric(saved, setting, name)
                    if abs(recomputed - expected) > 100.0 * CHECK_TOLERANCE:
                        raise ValueError(
                            f"{run} seed {s} {setting} {name}: per-query {recomputed:.4f} "
                            f"!= saved {expected:.4f}"
                        )
                bootstrap = block["recall@1"]["bootstrap"][str(s)]["difference"]
                if abs(bootstrap - block["recall@1"]["per_seed"][str(s)]) > 100.0 * CHECK_TOLERANCE:
                    raise ValueError(f"seed {s} {setting}: bootstrap and per-query differences disagree")


# Object overlap

def object_overlap_comparison(results: Results, seeds=TRAIN_SEEDS) -> dict | None:
    """Action-contrast pairwise accuracy (percent) by object overlap, states-only vs. transition.

    Per subgroup: pair and query counts, per-seed accuracy of each model, their
    means and sample std, and the transition minus states-only difference
    (percentage points) per seed and of the means. The "all" row is the
    existing opposite_action pairwise accuracy. None if a run lacks the block.
    """
    runs = {}
    for key, run in (("state_only", STATE_ONLY_RUN), ("transition", TRANSITION_RUN)):
        runs[key] = [load_json(path) for s in seeds if (path := results.path(f"{run}_seed{s}.json"))]
        if len(runs[key]) != len(seeds) or any(
            not (r.get("action_contrast") or {}).get("by_object_overlap") for r in runs[key]
        ):
            return None

    def row(negative_type: str, group: str) -> dict:
        blocks = [r["action_contrast"][group][negative_type] for r in runs["transition"]]
        out = {"num_negatives": blocks[0]["num_negatives"], "num_queries": blocks[0]["num_queries"]}
        for key in ("state_only", "transition"):
            per_seed = [metric(r, "action_contrast", "pairwise_accuracy", negative_type, group) for r in runs[key]]
            out[key] = {
                "mean": float(np.mean(per_seed)),
                "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None,
                "per_seed": dict(zip(map(str, seeds), per_seed)),
            }
        out["difference_pp"] = out["transition"]["mean"] - out["state_only"]["mean"]
        out["difference_pp_per_seed"] = {
            s: out["transition"]["per_seed"][s] - out["state_only"]["per_seed"][s] for s in map(str, seeds)
        }
        return out

    subgroups = {key: row(key, "by_object_overlap") for key, _, _ in OVERLAP_TYPES}
    total = row("opposite_action", "by_negative_type")
    if sum(g["num_negatives"] for g in subgroups.values()) != total["num_negatives"]:
        raise ValueError("object-overlap subgroups do not add up to the action-contrast negatives")
    return {
        "metric": "action-contrast pairwise accuracy (percent; a tie counts as half)",
        "split": "test",
        "candidate_file": "data/annotations/action_contrast.jsonl",
        "state_only_run": STATE_ONLY_RUN,
        "transition_run": TRANSITION_RUN,
        "seeds": list(seeds),
        "subgroups": subgroups,
        "all": total,
    }


def object_overlap_markdown(comparison: dict) -> list[str]:
    seeds = ", ".join(map(str, comparison["seeds"]))

    def line(label: str, g: dict) -> str:
        cells = [
            f"{g['num_negatives']:,}", f"{g['num_queries']:,}",
            f"{g['state_only']['mean']:.1f} ± {g['state_only']['std']:.1f}",
            f"{g['transition']['mean']:.1f} ± {g['transition']['std']:.1f}",
            f"{g['difference_pp']:+.1f}",
            " / ".join(f"{d:+.1f}" for d in g["difference_pp_per_seed"].values()),
        ]
        return "| " + " | ".join([label, *cells]) + " |"

    return [
        "# Action-Contrast Pairwise Accuracy by Object Overlap",
        "",
        "States-only model vs. transition model (two-stage token reranker), test split,",
        "`data/annotations/action_contrast.jsonl`. Each opposite-action negative is grouped by",
        "its object overlap with the target, with the tier rule of `build_action_contrast_set`:",
        "same primary object, another shared object, or no shared object. Pairwise accuracy is",
        "the share of (target, negative) pairs where the target scores higher (a tie counts as",
        f"half); mean ± sample std over seeds {seeds}. Δ is transition minus states-only in",
        "percentage points. Generated by `python -m src.models.transition_model.pipelines.report`",
        f"from the `action_contrast.by_object_overlap` blocks of the result files; full precision in `{OVERLAP_FILE}.json`.",
        "",
        "| Subgroup | Pairs | Queries | States-only (%) | States + transitions (%) | Δ (pp) | Δ per seed (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *(line(label, comparison["subgroups"][key]) for key, label, _ in OVERLAP_TYPES),
        line("All opposite-action negatives", comparison["all"]),
    ]


def write_object_overlap(results: Results) -> dict | None:
    """Write the object-overlap comparison as JSON and Markdown to the first result folder."""
    comparison = object_overlap_comparison(results)
    if comparison is None:
        return None
    folder = results.folders[0]
    (folder / f"{OVERLAP_FILE}.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    (folder / f"{OVERLAP_FILE}.md").write_text("\n".join(object_overlap_markdown(comparison)) + "\n", encoding="utf-8")
    return comparison


# LaTeX

def fmt(mean, std=None, digits: int = 1, bold: bool = False) -> str:
    if mean is None:
        return "--"
    text = f"{mean:.{digits}f}"
    if bold:
        text = rf"\textbf{{{text}}}"
    return rf"\ms{{{text}}}{{{std:.{digits}f}}}" if std is not None else text


def signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", "$-$")


def table_rows(rows: list[tuple[str, list[dict]]], columns: list[tuple]) -> list[str]:
    """Format rows of mean +- std; the best mean of each column is bold."""
    cells = [[mean_std(runs, *column) for column in columns] for _, runs in rows]
    best = [max((c[j][0] for c in cells if c[j][0] is not None), default=None) for j in range(len(columns))]
    lines = []
    for (label, _), row in zip(rows, cells):
        values = [
            fmt(m, s, bold=m is not None and best[j] is not None and abs(m - best[j]) < 1e-9)
            for j, (m, s, _) in enumerate(row)
        ]
        lines.append(" & ".join([label, *values]) + r" \\")
    return lines


def write(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("% Generated by src/models/transition_model/pipelines/report.py; do not edit.\n"
                    + "\n".join(lines) + "\n", encoding="utf-8")


def main_table(results: Results) -> list[str]:
    rows = [(label, results.runs(stem)) for stem, label in BASELINES]
    rows += [
        (r"\texttt{no\_transition}", results.runs("ablation_no_transition")),
        (r"States only", results.runs(STATE_ONLY_RUN)),
        (r"States + $\Delta z$ (ours)", results.runs(TRANSITION_RUN)),
    ]
    columns = [
        ("full", "recall@1"), ("full", "recall@5"), ("full", "recall@10"), ("full", "mrr"),
        ("hard_negative", "recall@1"), ("hard_negative", "mrr"),
        ("action_contrast", "recall@1"), ("action_contrast", "mrr"),
    ]
    body = table_rows(rows, columns)
    return [*body[:-2], r"\midrule", *body[-2:]]


def paired_table(comparison: dict) -> list[str]:
    seeds = comparison["seeds"]
    lines = []
    for setting, block in comparison["settings"].items():
        c = block["recall@1"]
        cells = []
        for s in seeds:
            b = c["bootstrap"][str(s)]
            cells += [signed(b["difference"]), f"[{signed(b['ci95'][0])}, {signed(b['ci95'][1])}]"]
        mark = r"\checkmark" if c["criterion_met"] else "--"
        lines.append(" & ".join([SETTING_NAMES[setting], fmt(c["state_only"]), fmt(c["transition"]), *cells, mark]) + r" \\")
    return lines


def bytype_table(results: Results) -> list[str]:
    rows = [
        ("CLIP", results.runs("clip_baseline")),
        ("V-JEPA~2", results.runs("vjepa_baseline")),
        (r"\texttt{no\_transition}", results.runs("ablation_no_transition")),
        (r"States only", results.runs(STATE_ONLY_RUN)),
        (r"States + $\Delta z$ (ours)", results.runs(TRANSITION_RUN)),
    ]
    columns = [("hard_negative", "pairwise_accuracy", t) for t in NEGATIVE_TYPES]
    columns.append(("action_contrast", "pairwise_accuracy", "opposite_action"))
    body = table_rows(rows, columns)
    return [*body[:-2], r"\midrule", *body[-2:]]


def overlap_table(comparison: dict) -> list[str]:
    """Rows: subgroup, pairs, states-only, transition, difference (pp)."""
    lines = []
    for key, label, _ in (*OVERLAP_TYPES, ("all", "All", "All")):
        g = comparison["all"] if key == "all" else comparison["subgroups"][key]
        if key == "all":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            label, f"{g['num_negatives']:,}".replace(",", "{,}"),
            fmt(g["state_only"]["mean"], g["state_only"]["std"]),
            fmt(g["transition"]["mean"], g["transition"]["std"]),
            signed(g["difference_pp"], 1),
        ]) + r" \\")
    return lines


def ablation_table(results: Results) -> list[str]:
    columns = [("full", "mrr"), ("hard_negative", "mrr"), ("action_contrast", "recall@1")]
    lines = []
    for stem, label, video_input, scorer, stage in ABLATIONS:
        runs = results.runs(stem)
        if not runs:
            continue
        if stem == STATE_ONLY_RUN:
            lines.append(r"\midrule")
        cells = [fmt(*mean_std(runs, *column)[:2]) for column in columns]
        lines.append(" & ".join([label, video_input, scorer, stage, str(len(runs)), *cells]) + r" \\")
    return lines


def reverse_table(results: Results) -> list[str]:
    columns = [("full", "mrr"), ("hard_negative", "mrr"), ("action_contrast", "recall@1")]
    lines = []
    for stem, label in REVERSED:
        forward, reverse = results.runs(stem), results.runs(stem, suffix="_reversed")
        if not forward or not reverse:
            continue
        if stem == STATE_ONLY_RUN and lines:
            lines.append(r"\midrule")
        cells = []
        for column in columns:
            f, r = mean_std(forward, *column)[0], mean_std(reverse, *column)[0]
            cells += [fmt(f), fmt(r), "--" if f is None or r is None else signed(r - f, 1)]
        lines.append(" & ".join([label, str(len(reverse)), *cells]) + r" \\")
    return lines


def latex_escape(text: str) -> str:
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(special.get(c, "\\" + c if c in "&%$#_{}" else c) for c in text)


def error_section(errors: dict) -> list[list[str]] | None:
    """Return (table rows, subsection lines) from the T4.1 output, or None if no model is in it.

    Shares are of each model's failed full-retrieval queries; examples are the
    first transition-model example of each observed category (query, target, top retrieved).
    """
    summary = errors.get("summary", {})
    models = [(name, label) for name, label in ERROR_MODELS if name in summary]
    if not models:
        return None
    rows = []
    for key, label in ERROR_CATEGORIES:
        cells = []
        for name, _ in models:
            block = summary[name]
            share = 100.0 * block["counts"].get(key, 0) / max(block["num_errors"], 1)
            cells.append(f"{share:.1f}")
        rows.append(" & ".join([label, *cells]) + r" \\")
    failures = " & ".join(
        ["Failed queries", *(f"{summary[n]['num_errors']:,}".replace(",", "{,}") for n, _ in models)]
    )
    examples = []
    transition_examples = summary.get(TRANSITION_RUN, {}).get("examples", {})
    for key, label in ERROR_CATEGORIES:
        for example in transition_examples.get(key, [])[:1]:
            examples.append(
                rf"\item \emph{{{label}}}: ``{latex_escape(str(example.get('text_query', '')))}'' "
                rf"(target {latex_escape(str(example.get('target_video_id', '')))}, rank "
                rf"{example.get('target_rank', '--')}; top retrieved "
                rf"{latex_escape(str(example.get('retrieved_video_id', '')))}"
                + (rf", ``{latex_escape(str(example['retrieved_label']))}''" if example.get("retrieved_label") else "")
                + ")."
            )
    seeds = sorted({m.group(1) for f in errors.get("ranking_files", []) if (m := re.search(r"_seed(\d+)", f))})
    seed_note = f" Trained models: seed {', '.join(seeds)}." if seeds else ""
    lines = [
        r"\subsection{Error Analysis}",
        r"\label{sec:errors}",
        r"For each query whose target is not ranked first in full retrieval, the",
        r"top-ranked wrong video is compared with the target using SSv2 templates,",
        r"labels, and object names, and the failure is assigned to one of six",
        r"categories. The rules sort failures for inspection; they are heuristics, not",
        r"ground truth. Table~\ref{tab:errors} gives the share of each category.",
        r"\begin{table}[!t]",
        r"\caption{Categories of failed full-retrieval queries (share of each model's",
        r"failures, percent)." + seed_note + "}",
        r"\label{tab:errors}",
        r"\centering",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\begin{{tabular}}{{l{'c' * len(models)}}}",
        r"\toprule",
        " & ".join(["Category", *(label for _, label in models)]) + r" \\",
        r"\midrule",
        r"\tabinput{generated/tab_errors.tex}",
        r"\midrule",
        failures + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    if examples:
        lines += [r"Representative transition-model failures, one per observed category:", r"\begin{itemize}",
                  *examples, r"\end{itemize}"]
    return [rows, lines]


def number_macros(results: Results, comparison: dict) -> list[str]:
    """Macros for every number the paper text quotes (percentages, no % sign)."""
    short = {"full": "Full", "hard_negative": "Hn", "action_contrast": "Ac"}
    metric_short = {"recall@1": "Rone", "recall@5": "Rfive", "recall@10": "Rten", "mrr": "Mrr"}
    models = {prefix: results.runs(stem) for prefix, stem in MACRO_MODELS.items()}
    models.update({
        prefix + "Rev": results.runs(MACRO_MODELS[prefix], suffix="_reversed")
        for prefix in REVERSED_MACRO_MODELS
    })
    lines = []

    def define(name: str, value) -> None:
        lines.append(rf"\newcommand{{\{name}}}{{{value}}}")

    for model, runs in models.items():
        if runs and not model.endswith("Rev"):
            define(model + "Runs", len(runs))
        for setting in SETTINGS:
            for name in metric_short:
                mean, _, n = mean_std(runs, setting, name)
                if n:
                    define(model + short[setting] + metric_short[name], f"{mean:.1f}")
        for negative_type, tag in zip(NEGATIVE_TYPES, ("Opp", "Same", "Other")):
            mean, _, n = mean_std(runs, "hard_negative", "pairwise_accuracy", negative_type)
            if n:
                define(model + "Pair" + tag, f"{mean:.1f}")
        mean, _, n = mean_std(runs, "action_contrast", "pairwise_accuracy", "opposite_action")
        if n:
            define(model + "AcPair", f"{mean:.1f}")
        for negative_type, _, tag in OVERLAP_TYPES:
            mean, _, n = mean_std(runs, "action_contrast", "pairwise_accuracy", negative_type, "by_object_overlap")
            if n:
                define(model + "AcPair" + tag, f"{mean:.1f}")
    for setting, block in comparison["settings"].items():
        for name in ("recall@1", "mrr"):
            c = block[name]
            prefix = "Delta" + short[setting] + metric_short[name]
            per_seed = list(c["per_seed"].values())
            define(prefix, signed(c["difference"]))
            define(prefix + "SeedMin", signed(min(per_seed)))
            define(prefix + "SeedMax", signed(max(per_seed)))
        bootstrap = block["recall@1"]["bootstrap"]
        prefix = "Delta" + short[setting] + "Rone"
        for s, b in bootstrap.items():
            word = SEED_WORDS.get(int(s), "Seed" + "".join(chr(ord("a") + int(d)) for d in s))
            define(prefix + word, signed(b["difference"]))
            define(prefix + "Low" + word, signed(b["ci95"][0]))
            define(prefix + "High" + word, signed(b["ci95"][1]))
        define(prefix + "LowMin", signed(min(b["ci95"][0] for b in bootstrap.values())))
        define(prefix + "HighMax", signed(max(b["ci95"][1] for b in bootstrap.values())))
    for name, key in (("TransitionEpochs", "Transition"), ("StateOnlyEpochs", "StateOnly")):
        define(name, ", ".join(str(r.get("best_epoch")) for r in models[key]))
    define("BootstrapSamples", f"{comparison['bootstrap_samples']:,}".replace(",", "{,}"))
    return lines


# Main function

def build_report(result_dirs, output_dir: Path, samples: int = BOOTSTRAP_SAMPLES) -> dict:
    results = Results(result_dirs)
    comparison = paired_comparison(results, samples=samples)
    check_against_saved(results, comparison)
    (results.folders[0] / "transition_vs_state_only_paired_bootstrap.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    write(output_dir / "numbers.tex", number_macros(results, comparison))
    write(output_dir / "tab_main.tex", main_table(results))
    write(output_dir / "tab_paired.tex", paired_table(comparison))
    write(output_dir / "tab_bytype.tex", bytype_table(results))
    overlap = write_object_overlap(results)
    if overlap is None:
        (output_dir / "tab_overlap.tex").unlink(missing_ok=True)
    else:
        write(output_dir / "tab_overlap.tex", overlap_table(overlap))
    write(output_dir / "tab_ablation.tex", ablation_table(results))
    write(output_dir / "tab_reverse.tex", reverse_table(results))
    # The error-analysis subsection exists only when the T4.1 output does.
    error_path = results.path(ERROR_FILE)
    section = error_section(load_json(error_path)) if error_path else None
    if section is None:
        for name in ("tab_errors.tex", "sec_errors.tex"):
            (output_dir / name).unlink(missing_ok=True)
    else:
        rows, lines = section
        write(output_dir / "tab_errors.tex", rows)
        write(output_dir / "sec_errors.tex", lines)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--result-dir", type=Path, nargs="+", default=[RESULT_ROOT],
                        help="result folders; a file in a later folder replaces the same file in an earlier one")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT / "reports" / "latex_tables")
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = parser.parse_args()
    comparison = build_report(args.result_dir, args.output_dir, args.bootstrap_samples)
    for setting, block in comparison["settings"].items():
        c = block["recall@1"]
        seeds = "  ".join(
            f"{s}: {b['difference']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]"
            for s, b in c["bootstrap"].items()
        )
        print(f"{setting:16s} R@1 states-only {c['state_only']:6.2f}  transition {c['transition']:6.2f}  {seeds}  "
              f"criterion {'met' if c['criterion_met'] else 'not met'}")
    print(f"wrote {args.output_dir}/ and {args.result_dir[0] / 'transition_vs_state_only_paired_bootstrap.json'}")


if __name__ == "__main__":
    main()
