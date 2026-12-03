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
- tab_pairwise_accuracy.tex and tab_pairwise_bootstrap.tex (complete table
  environments, need booktabs), only if the pair_scores_*.jsonl files of the
  states-only and transition models exist: pairwise accuracy by negative type
  and its transition minus states-only paired bootstrap per seed (see
  pairwise_bootstrap_analysis);
- tab_reverse.tex: sequence models evaluated with states reversed in time;
- sec_errors.tex and tab_errors.tex, only if error_analysis.json exists (T4.1).

The transition vs. states-only confidence intervals come from the shared evaluator
(src.eval.evaluate.paired_bootstrap_recall_at_1, T3.2): one paired bootstrap per
seed, resampling queries paired by query_id. The success criterion of PRD
Section 7 holds when every seed's CI excludes zero on the same side. The result
is also written to transition_vs_state_only_paired_bootstrap.json in the first --result-dir,
and the object-overlap comparison to action_contrast_object_overlap.json and .md there,
and the pairwise-accuracy bootstrap to transition_vs_state_only_pairwise_accuracy.csv,
transition_vs_state_only_pairwise_bootstrap.csv, and its .json (with the input checks).
Nothing is recomputed from features, and the metrics recomputed from the
per-query ranks are checked against the saved JSON.

    python -m src.models.transition_model.pipelines.report
    # only the pairwise-accuracy bootstrap, tables into outputs/reports/:
    python -m src.models.transition_model.pipelines.report --only-pairwise --output-dir outputs/reports
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from config import ANNOTATION_ROOT, OUTPUT_ROOT, RESULT_ROOT, TRAIN_SEEDS
from src.data.candidate_sets import _primary_object, _row_label, _row_objects
from src.data.dataset import load_annotations
from src.eval.evaluate import is_opposite_action, paired_bootstrap_recall_at_1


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
# Pairwise-accuracy bootstrap: (candidate set, negative type or None for every negative,
# saved by_negative_type block, label). The types are those of the candidate files.
PAIRWISE_CATEGORIES = (
    ("hard_negative", "opposite_action", "opposite_action", "Opposite action, same primary object"),
    ("hard_negative", "same_objects", "same_objects", "Different action, shared object"),
    ("hard_negative", "other_action", "other_action", "Other actions"),
    ("action_contrast", None, "opposite_action", "Action-contrast negatives"),
)
CANDIDATE_FILES = {"hard_negative": "hard_negatives.jsonl", "action_contrast": "action_contrast.jsonl"}
PAIRWISE_FILE = "transition_vs_state_only_pairwise_bootstrap"
PAIRWISE_ACCURACY_FILE = "transition_vs_state_only_pairwise_accuracy"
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


# Pairwise accuracy by negative type: paired bootstrap

def load_pair_scores(results: Results, run: str, seed: int) -> dict[tuple[str, str], dict] | None:
    """(candidate set, query_id) -> pair-score record of one run, or None if the file is missing."""
    path = results.path(f"pair_scores_{run}_seed{seed}.jsonl")
    if path is None:
        return None
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                key = (record["set"], str(record["query_id"]))
                if key in records:
                    raise ValueError(f"{path.name}: duplicate {key}")
                records[key] = record
    return records


def query_pairs(record: dict, negative_type: str | None) -> tuple[int, int, int]:
    """(pairs, target strictly higher, ties) of one query's negatives of a type (None: all)."""
    target = str(record["target_video_id"])
    scores = dict(zip(map(str, record["candidate_video_ids"]), record["scores"]))
    negatives = [v for v in map(str, record["candidate_video_ids"]) if v != target]
    types = record["negative_types"]
    if len(types) != len(negatives):
        raise ValueError(f"negative_types do not match the negatives of {record['query_id']}")
    chosen = [v for v, t in zip(negatives, types) if negative_type is None or t == negative_type]
    target_score = scores[target]
    wins = sum(target_score > scores[v] for v in chosen)
    ties = sum(target_score == scores[v] for v in chosen)
    return len(chosen), wins, ties


def category_arrays(records: dict, candidate_set: str, negative_type: str | None) -> dict[str, np.ndarray]:
    """Per eligible query (sorted by query_id): pair count, strict wins, ties."""
    rows = []
    for (set_name, query_id), record in sorted(records.items()):
        if set_name == candidate_set:
            n, wins, ties = query_pairs(record, negative_type)
            if n:
                rows.append((query_id, n, wins, ties))
    return {
        "query_ids": np.array([r[0] for r in rows]),
        "pairs": np.array([r[1] for r in rows], dtype=np.float64),
        "wins": np.array([r[2] for r in rows], dtype=np.float64),
        "ties": np.array([r[3] for r in rows], dtype=np.float64),
    }


def pair_credit(arrays: dict) -> np.ndarray:
    """Per-query credit with the evaluator's rule: 1 per strict win, 1/2 per tie."""
    return arrays["wins"] + 0.5 * arrays["ties"]


def bootstrap_pairwise_difference(
    pairs: np.ndarray, state_only: np.ndarray, transition: np.ndarray,
    samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Paired query-level bootstrap of transition minus states-only pair-weighted accuracy.

    Each resample draws the eligible queries with replacement (the same draw for
    both models) and keeps all of their pairs; accuracy is pair-weighted (credit
    sum / pair sum), as in the evaluator. Percentile 95% CI, in percentage points,
    unrounded. Same generator and percentile rule as paired_bootstrap_recall_at_1.
    """
    if samples < 1:
        raise ValueError("samples must be positive")
    count = len(pairs)
    if count == 0:
        raise ValueError("no eligible queries")
    delta = transition - state_only
    rng = np.random.default_rng(seed)
    draws = np.empty(samples)
    for i in range(samples):
        indices = rng.integers(0, count, size=count)
        draws[i] = delta[indices].sum() / pairs[indices].sum()
    low, high = np.percentile(draws, [2.5, 97.5])
    total = pairs.sum()
    return {
        "state_only": 100.0 * state_only.sum() / total,
        "transition": 100.0 * transition.sum() / total,
        "difference": 100.0 * delta.sum() / total,
        "ci95": [100.0 * float(low), 100.0 * float(high)],
        "num_queries": int(count),
        "num_pairs": int(total),
    }


def check_negative_types(records: dict, videos: dict[str, dict]) -> dict:
    """Recompute every negative's category from the test annotations; count disagreements.

    hard_negative: opposite_action = opposite label and same primary object;
    same_objects = different label sharing an object; other_action = different
    label sharing no object. action_contrast: opposite label.
    """
    counts: dict[str, dict[str, int]] = {}
    for (set_name, _), record in records.items():
        target_id = str(record["target_video_id"])
        target = videos[target_id]
        negatives = [v for v in map(str, record["candidate_video_ids"]) if v != target_id]
        for video_id, kind in zip(negatives, record["negative_types"]):
            other = videos[video_id]
            opposite = is_opposite_action(_row_label(target), _row_label(other))
            different = _row_label(target) != _row_label(other)
            shared = bool(_row_objects(target) & _row_objects(other))
            primary = _primary_object(target)
            same_primary = bool(primary) and _primary_object(other) == primary
            if set_name == "action_contrast":
                ok = opposite
            elif kind == "opposite_action":
                ok = opposite and same_primary
            elif kind == "same_objects":
                ok = different and shared
            elif kind == "other_action":
                ok = different and not shared
            else:
                ok = False
            block = counts.setdefault(f"{set_name}/{kind}", {"negatives": 0, "disagreements": 0})
            block["negatives"] += 1
            block["disagreements"] += int(not ok)
    return counts


def check_candidates(records: dict, candidate_rows: dict[tuple[str, str], dict]) -> dict:
    """Compare scored rows with the candidate files: same targets, candidates, order, and types."""
    mismatched = [
        key for key, record in records.items()
        if key not in candidate_rows
        or str(record["target_video_id"]) != str(candidate_rows[key]["target_video_id"])
        or list(map(str, record["candidate_video_ids"])) != list(map(str, candidate_rows[key]["candidate_video_ids"]))
        or record["negative_types"] != candidate_rows[key].get("negative_types")
    ]
    missing = sorted(set(candidate_rows) - set(records))
    return {"scored_rows": len(records), "mismatched_rows": len(mismatched), "unscored_rows": len(missing),
            "examples": [list(k) for k in (mismatched + missing)[:5]]}


def pairwise_bootstrap_analysis(
    results: Results, seeds=TRAIN_SEEDS, samples: int = BOOTSTRAP_SAMPLES, seed: int = BOOTSTRAP_SEED,
    annotation_root: Path = ANNOTATION_ROOT,
) -> dict | None:
    """Transition minus states-only pairwise accuracy by negative type, with input checks.

    Reads pair_scores_<run>_seed<s>.jsonl (written by train_token_reranker) of both
    models; None if any is missing. Before the bootstrap it checks, per seed, that
    both models scored the same rows as the candidate files (same query, target,
    candidates, order, types), that the result file's seed matches, that every
    negative's type agrees with a recomputation from the test annotations, and that
    the pairwise accuracy, pair and query counts recomputed from the scores match
    the saved result files. Mismatched rows or a saved accuracy that is not
    reproduced raise; type disagreements and ties are reported, not changed.
    Each seed is analysed separately with the same bootstrap seed.
    """
    scores = {}
    for key, run in (("state_only", STATE_ONLY_RUN), ("transition", TRANSITION_RUN)):
        for s in seeds:
            scores[key, s] = load_pair_scores(results, run, s)
            if scores[key, s] is None:
                return None

    candidate_rows = {}
    for set_name, name in CANDIDATE_FILES.items():
        with (Path(annotation_root) / name).open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    candidate_rows[set_name, str(row["query_id"])] = row
    videos = {str(r["video_id"]): r for r in load_annotations(Path(annotation_root) / "test.jsonl")}

    checks = {"seeds": {}}
    rows = []
    for s in seeds:
        so, tr = scores["state_only", s], scores["transition", s]
        seed_checks = {
            "state_only_vs_candidate_files": check_candidates(so, candidate_rows),
            "transition_vs_candidate_files": check_candidates(tr, candidate_rows),
            "same_rows_both_models": so.keys() == tr.keys() and all(
                so[k]["candidate_video_ids"] == tr[k]["candidate_video_ids"]
                and so[k]["negative_types"] == tr[k]["negative_types"] for k in so
            ),
        }
        for name in ("state_only_vs_candidate_files", "transition_vs_candidate_files"):
            if seed_checks[name]["mismatched_rows"]:
                raise ValueError(f"seed {s}: {name}: {seed_checks[name]}")
        if not seed_checks["same_rows_both_models"]:
            raise ValueError(f"seed {s}: the two models scored different query-negative pairs")
        seed_checks["negative_types_vs_annotations"] = check_negative_types(tr, videos)

        saved = {}
        for key, run in (("state_only", STATE_ONLY_RUN), ("transition", TRANSITION_RUN)):
            saved[key] = load_json(results.path(f"{run}_seed{s}.json"))
            if saved[key].get("seed") not in (None, s):
                raise ValueError(f"{run}_seed{s}.json records seed {saved[key]['seed']}")

        reproduction = {}
        for candidate_set, negative_type, saved_type, label in PAIRWISE_CATEGORIES:
            arrays = {"state_only": category_arrays(so, candidate_set, negative_type),
                      "transition": category_arrays(tr, candidate_set, negative_type)}
            if not (np.array_equal(arrays["state_only"]["query_ids"], arrays["transition"]["query_ids"])
                    and np.array_equal(arrays["state_only"]["pairs"], arrays["transition"]["pairs"])):
                raise ValueError(f"seed {s} {label}: eligible queries or pairs differ between models")
            for key in ("state_only", "transition"):
                block = saved[key][candidate_set]["by_negative_type"][saved_type]
                a = arrays[key]
                recomputed = float(pair_credit(a).sum() / a["pairs"].sum())
                diff = abs(recomputed - block["pairwise_accuracy"])
                reproduction[f"{key}/{label}"] = {
                    "saved": block["pairwise_accuracy"], "recomputed": recomputed, "abs_diff": diff,
                    "num_pairs": int(a["pairs"].sum()), "saved_num_negatives": block["num_negatives"],
                    "num_queries": len(a["pairs"]), "saved_num_queries": block["num_queries"],
                    "ties": int(a["ties"].sum()),
                }
                if diff > CHECK_TOLERANCE or int(a["pairs"].sum()) != block["num_negatives"] \
                        or len(a["pairs"]) != block["num_queries"]:
                    raise ValueError(f"seed {s} {key} {label}: saved metrics not reproduced: "
                                     f"{reproduction[f'{key}/{label}']}")
            boot = bootstrap_pairwise_difference(
                arrays["state_only"]["pairs"], pair_credit(arrays["state_only"]),
                pair_credit(arrays["transition"]), samples, seed,
            )
            strict = {key: 100.0 * arrays[key]["wins"].sum() / arrays[key]["pairs"].sum() for key in arrays}
            rows.append({
                "category": label, "candidate_set": candidate_set, "negative_type": negative_type or "all",
                "seed": s, "num_queries": boot["num_queries"], "num_pairs": boot["num_pairs"],
                "state_only_accuracy_pp": boot["state_only"], "transition_accuracy_pp": boot["transition"],
                "delta_pp": boot["difference"], "ci95_low_pp": boot["ci95"][0], "ci95_high_pp": boot["ci95"][1],
                "ties_state_only": int(arrays["state_only"]["ties"].sum()),
                "ties_transition": int(arrays["transition"]["ties"].sum()),
                "state_only_strict_accuracy_pp": strict["state_only"],
                "transition_strict_accuracy_pp": strict["transition"],
                "bootstrap_samples": samples, "bootstrap_seed": seed,
            })
        seed_checks["saved_pairwise_accuracy"] = reproduction
        checks["seeds"][str(s)] = seed_checks

    summary = []
    for _, _, _, label in PAIRWISE_CATEGORIES:
        per_seed = [r for r in rows if r["category"] == label]
        so_values = [r["state_only_accuracy_pp"] for r in per_seed]
        tr_values = [r["transition_accuracy_pp"] for r in per_seed]
        summary.append({
            "category": label,
            "num_queries": per_seed[0]["num_queries"],
            "num_pairs": per_seed[0]["num_pairs"],
            "same_counts_all_seeds": len({(r["num_queries"], r["num_pairs"]) for r in per_seed}) == 1,
            "state_only_mean_pp": float(np.mean(so_values)),
            "state_only_std_pp": float(np.std(so_values, ddof=1)) if len(so_values) > 1 else None,
            "transition_mean_pp": float(np.mean(tr_values)),
            "transition_std_pp": float(np.std(tr_values, ddof=1)) if len(tr_values) > 1 else None,
            "improvement_pp": float(np.mean(tr_values) - np.mean(so_values)),
            "consistent_improvement": all(r["ci95_low_pp"] > 0 for r in per_seed),
        })
    return {
        "metric": "pairwise accuracy, pair-weighted: share of (target, negative) pairs where the target "
                  "scores higher; a tie counts as half (evaluator rule); percent",
        "method": "paired query-level bootstrap per training seed: eligible queries drawn with replacement, "
                  "all pairs of a drawn query kept, same draw for both models; percentile 95% CI; "
                  "numpy default_rng(bootstrap_seed), as paired_bootstrap_recall_at_1",
        "note": "exploratory subgroup analysis; consistent_improvement (every seed's CI above zero) "
                "is not adjusted for multiple comparisons",
        "seeds": list(seeds), "bootstrap_samples": samples, "bootstrap_seed": seed,
        "state_only_run": STATE_ONLY_RUN, "transition_run": TRANSITION_RUN,
        "checks": checks, "per_seed": rows, "summary": summary,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pairwise_accuracy_table(analysis: dict) -> list[str]:
    """Table A: complete booktabs table of pairwise accuracy by negative type."""
    seeds = ", ".join(map(str, analysis["seeds"]))
    lines = [
        "% Generated by src/models/transition_model/pipelines/report.py; do not edit. Needs booktabs.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pairwise accuracy (\%) by negative candidate type on the test split: the share of",
        r"(target, negative) pairs in which the target scores higher (a tie counts as half), mean",
        rf"$\pm$ sample standard deviation over training seeds {seeds}. Improvement is states with",
        r"transitions minus states only, in percentage points.}",
        r"\label{tab:pairwise-accuracy-by-type}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Negative candidate type & States only & States with transitions & Improvement (pp) \\",
        r"\midrule",
    ]
    for row in analysis["summary"]:
        if row["category"] == "Action-contrast negatives":
            lines.append(r"\midrule")
        lines.append(" & ".join([
            row["category"],
            rf"{row['state_only_mean_pp']:.2f} $\pm$ {row['state_only_std_pp']:.2f}",
            rf"{row['transition_mean_pp']:.2f} $\pm$ {row['transition_std_pp']:.2f}",
            signed(row["improvement_pp"]),
        ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


def pairwise_bootstrap_table(analysis: dict) -> list[str]:
    """Table B: complete booktabs table of per-seed differences with paired-bootstrap CIs."""
    seeds = analysis["seeds"]
    samples = f"{analysis['bootstrap_samples']:,}".replace(",", "{,}")
    lines = [
        "% Generated by src/models/transition_model/pipelines/report.py; do not edit. Needs booktabs.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Pairwise-accuracy improvement (states with transitions minus states only, percentage",
        r"points) per training seed, with percentile 95\% confidence intervals from " + samples,
        r"paired bootstrap resamples of test queries (all negative pairs of a resampled query are kept;",
        rf"bootstrap seed {analysis['bootstrap_seed']}). Consistent improvement: all three intervals lie above zero.",
        r"Exploratory subgroup analysis, not adjusted for multiple comparisons.}",
        r"\label{tab:pairwise-bootstrap}",
        r"\begin{tabular}{l" + "c" * len(seeds) + "c}",
        r"\toprule",
        " & ".join(["Negative candidate type", *(f"Seed {s}: $\\Delta$ [95\\% CI]" for s in seeds),
                    "Consistent improvement"]) + r" \\",
        r"\midrule",
    ]
    for row in analysis["summary"]:
        if row["category"] == "Action-contrast negatives":
            lines.append(r"\midrule")
        cells = []
        for s in seeds:
            r = next(r for r in analysis["per_seed"] if r["category"] == row["category"] and r["seed"] == s)
            cells.append(f"{signed(r['delta_pp'])} [{signed(r['ci95_low_pp'])}, {signed(r['ci95_high_pp'])}]")
        lines.append(" & ".join([row["category"], *cells,
                                 "Yes" if row["consistent_improvement"] else "No"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return lines


def write_pairwise(
    results: Results, output_dir: Path, samples: int = BOOTSTRAP_SAMPLES, annotation_root: Path = ANNOTATION_ROOT,
) -> dict | None:
    """Run the pairwise bootstrap; write CSV and JSON to the first result folder, tables to output_dir."""
    analysis = pairwise_bootstrap_analysis(results, samples=samples, annotation_root=annotation_root)
    if analysis is None:
        for name in ("tab_pairwise_accuracy.tex", "tab_pairwise_bootstrap.tex"):
            (Path(output_dir) / name).unlink(missing_ok=True)
        return None
    folder = results.folders[0]
    write_csv(folder / f"{PAIRWISE_FILE}.csv", analysis["per_seed"])
    write_csv(folder / f"{PAIRWISE_ACCURACY_FILE}.csv", analysis["summary"])
    (folder / f"{PAIRWISE_FILE}.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    output_dir = Path(output_dir)
    for name, lines in (("tab_pairwise_accuracy.tex", pairwise_accuracy_table(analysis)),
                        ("tab_pairwise_bootstrap.tex", pairwise_bootstrap_table(analysis))):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return analysis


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
    write_pairwise(results, output_dir, samples)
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
    parser.add_argument("--only-pairwise", action="store_true",
                        help="run only the pairwise-accuracy bootstrap by negative type")
    args = parser.parse_args()
    if args.only_pairwise:
        analysis = write_pairwise(Results(args.result_dir), args.output_dir, args.bootstrap_samples)
        if analysis is None:
            raise SystemExit("pair_scores_*.jsonl of both models are missing; run train_token_reranker --eval-only")
        for row in analysis["summary"]:
            cells = "  ".join(
                f"{r['seed']}: {r['delta_pp']:+.2f} [{r['ci95_low_pp']:+.2f}, {r['ci95_high_pp']:+.2f}]"
                for r in analysis["per_seed"] if r["category"] == row["category"]
            )
            print(f"{row['category']:38s} states-only {row['state_only_mean_pp']:6.2f}  "
                  f"transition {row['transition_mean_pp']:6.2f}  {cells}  "
                  f"consistent {'yes' if row['consistent_improvement'] else 'no'}")
        print(f"wrote {args.result_dir[0] / PAIRWISE_FILE}.csv/.json, {PAIRWISE_ACCURACY_FILE}.csv, "
              f"and {args.output_dir}/tab_pairwise_*.tex")
        return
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
