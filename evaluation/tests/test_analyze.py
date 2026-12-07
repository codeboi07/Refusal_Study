import json

import pytest

from evaluation.core.metrics import two_way_anova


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
