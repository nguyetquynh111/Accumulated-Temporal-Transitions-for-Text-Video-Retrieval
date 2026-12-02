# CLIP Frame Averaging Baseline: Action-Contrast Results

Zero-shot `openai/clip-vit-base-patch32`, 16 frames per video, frame embeddings
averaged over time. Test split, `data/annotations/action_contrast.jsonl`:
3,793 queries, each ranked against its target and 9 opposite-action videos
(0 skipped). Metrics come from the `action_contrast` block of
`outputs/results/clip_baseline.json`, written by
`python -m src.models.baselines.clip_baseline`.

| Method | Action-contrast R@1 (%) | Action-contrast MRR (%) | Action-contrast pairwise accuracy (%) |
|---|---|---|---|
| CLIP frame averaging | 47.8 | 64.8 | 82.6 |

Full precision (fractions):

- Recall@1: 0.4777221196941735
- MRR: 0.6478244066238403
- Pairwise accuracy (opposite action): 0.8256730234056888
