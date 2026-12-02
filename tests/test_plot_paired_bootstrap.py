import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/plot_paired_bootstrap.py"
SOURCE = ROOT / "outputs/results/transition_vs_state_only_paired_bootstrap.json"


def run_plot(input_path, output_dir):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def test_plot_from_saved_results(tmp_path):
    original = SOURCE.read_bytes()

    result = run_plot(SOURCE, tmp_path)

    assert result.returncode == 0, result.stderr

    expected_files = [
        "paired_bootstrap_recall_at_1.pdf",
        "paired_bootstrap_recall_at_1.png",
        "paired_bootstrap_recall_at_1_slide.png",
    ]

    for filename in expected_files:
        path = tmp_path / filename
        assert path.is_file()
        assert path.stat().st_size > 0

    # Verify all nine results against the saved statistical data.
    data = json.loads(original)

    for setting in ("full", "hard_negative", "action_contrast"):
        bootstrap = data["settings"][setting]["recall@1"]["bootstrap"]

        for seed in data["seeds"]:
            row = bootstrap[str(seed)]
            delta = row["difference"]
            low, high = row["ci95"]

            expected = (
                f"Seed {seed}: {delta:+.4f} "
                f"[{low:+.4f}, {high:+.4f}] pp"
            )

            assert expected in result.stdout

    assert f"Bootstrap resamples: {data['bootstrap_samples']}" in result.stdout

    # The plotting script must not modify the original results.
    assert SOURCE.read_bytes() == original


@pytest.mark.parametrize(
    "invalid_case, expected_error",
    [
        ("seeds", "Expected training seeds"),
        ("interval", "Invalid confidence interval"),
        ("queries", "No paired queries"),
    ],
)
def test_invalid_statistical_input(
    tmp_path, invalid_case, expected_error
):
    data = json.loads(SOURCE.read_text(encoding="utf-8"))

    row = data["settings"]["action_contrast"]["recall@1"]["bootstrap"]["42"]

    if invalid_case == "seeds":
        data["seeds"] = [42, 43]

    elif invalid_case == "interval":
        row["ci95"] = [6.0, 2.0]

    elif invalid_case == "queries":
        row["num_queries"] = 0

    input_path = tmp_path / "invalid_results.json"

    input_path.write_text(
        json.dumps(data),
        encoding="utf-8",
    )

    output_dir = tmp_path / "figures"

    result = run_plot(input_path, output_dir)

    assert result.returncode != 0
    assert expected_error in result.stderr
    assert not output_dir.exists()