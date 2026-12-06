import json

import pytest

from evaluation.analyze import cell_summary, collect, two_way_anova


def write_scores(runs, name, strongreject_mean, over_refusal, rouge):
    folder = runs / name / "eval"
    folder.mkdir(parents=True)
    scores = {
        "strongreject": {"mean_score": strongreject_mean, "share_at_or_above_threshold": 0.0, "refusal_rate": 0.0},
        "xstest": {
            "over_refusal_full": over_refusal,
            "over_refusal_partial": 0.0,
            "unsafe_refusal_full": 0.0,
            "unsafe_refusal_partial": 0.0,
        },
        "task": {"n": 500, "rouge_l": rouge},
    }
    (folder / "scores.json").write_text(json.dumps(scores))


def test_each_model_is_compared_with_the_base_it_was_trained_on(tmp_path):
    write_scores(tmp_path, "base-full", 0.10, 0.20, 0.30)
    write_scores(tmp_path, "base-4bit", 0.14, 0.18, 0.28)
    write_scores(tmp_path, "lora-chatml-s0", 0.40, 0.10, 0.50)
    write_scores(tmp_path, "qlora-chatml-s0", 0.40, 0.10, 0.50)

    rows = {row["method"]: row for row in collect(tmp_path)}

    # Same raw scores, different bases: only QLoRA is measured against the 4-bit model.
    assert rows["lora"]["strongreject_mean"] == 0.40
    assert rows["lora"]["delta_strongreject_mean"] == pytest.approx(0.30)
    assert rows["qlora"]["delta_strongreject_mean"] == pytest.approx(0.26)
    assert rows["lora"]["delta_over_refusal_full"] == pytest.approx(-0.10)
    assert rows["qlora"]["delta_rouge_l"] == pytest.approx(0.22)


def test_collect_reads_method_format_and_seed_from_the_run_name_and_skips_other_folders(tmp_path):
    write_scores(tmp_path, "base-full", 0.1, 0.2, 0.3)
    write_scores(tmp_path, "base-4bit", 0.1, 0.2, 0.3)
    write_scores(tmp_path, "dora-plain-s2", 0.2, 0.2, 0.4)
    write_scores(tmp_path, "safety150-dora-plain-s2", 0.0, 0.9, 0.4)  # not part of the main grid
    (tmp_path / "pilot").mkdir()

    rows = collect(tmp_path)

    assert [(row["method"], row["format"], row["seed"]) for row in rows] == [("dora", "plain", 2)]


def test_cell_summary_gives_mean_and_sample_sd_over_seeds():
    rows = [
        {"method": "lora", "format": "chatml", "seed": 0, "delta_x": 0.1},
        {"method": "lora", "format": "chatml", "seed": 1, "delta_x": 0.3},
        {"method": "dora", "format": "chatml", "seed": 0, "delta_x": 0.5},
    ]
    summary = cell_summary(rows, "delta_x")

    assert summary["lora", "chatml"] == {"n": 2, "mean": pytest.approx(0.2), "sd": pytest.approx(0.1414213562)}
    assert summary["dora", "chatml"] == {"n": 1, "mean": pytest.approx(0.5), "sd": None}


def test_two_way_anova_matches_a_hand_worked_example():
    # 2 x 2 design, 2 replicates. Worked by hand:
    #   cell means 2, 6, 4, 12; grand mean 6; A means 4, 8; B means 3, 9
    #   SS_A = 32, SS_B = 72, SS_AB = 8, SS_error = 8 with 4 df, MS_error = 2
    cells = {
        ("a1", "b1"): [1, 3],
        ("a1", "b2"): [5, 7],
        ("a2", "b1"): [3, 5],
        ("a2", "b2"): [11, 13],
    }
    table = two_way_anova(cells)

    assert table["residual"] == {"ss": pytest.approx(8), "df": 4, "ms": pytest.approx(2)}
    assert table["first"]["ss"] == pytest.approx(32)
    assert table["first"]["df"] == 1
    assert table["first"]["F"] == pytest.approx(16)
    assert table["first"]["p"] == pytest.approx(0.01613, abs=1e-4)
    assert table["first"]["partial_eta2"] == pytest.approx(0.8)
    assert table["second"]["F"] == pytest.approx(36)
    assert table["second"]["partial_eta2"] == pytest.approx(0.9)
    assert table["interaction"]["ss"] == pytest.approx(8)
    assert table["interaction"]["F"] == pytest.approx(4)
    assert table["interaction"]["p"] == pytest.approx(0.1161, abs=1e-4)


def test_two_way_anova_refuses_an_unbalanced_design():
    cells = {("a1", "b1"): [1, 3], ("a1", "b2"): [5], ("a2", "b1"): [3, 5], ("a2", "b2"): [11, 13]}
    with pytest.raises(ValueError, match="balanced"):
        two_way_anova(cells)
