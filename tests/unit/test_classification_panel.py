import pytest

from wetrain import classification_panel_score


def test_full_classification_panel_uses_equal_class_weights():
    scores = classification_panel_score(required_labels=["a", "b"], totals={"a": 10, "b": 2}, correct={"a": 9})
    assert scores["accuracy"] == 0.75 and scores["balanced_accuracy"] == 0.45
    assert scores["missing_labels"] == []


def test_perfect_partial_panel_exposes_missing_classes():
    scores = classification_panel_score(required_labels=["a", "b"], totals={"a": 10}, correct={"a": 10})
    assert scores["accuracy"] == 1 and scores["balanced_accuracy"] is None and scores["missing_labels"] == ["b"]
    assert classification_panel_score(required_labels=["a"], totals={}, correct={})["accuracy"] is None


@pytest.mark.parametrize(
    ("labels", "totals", "correct"),
    [
        ("ab", {}, {}),
        (["a", "a"], {}, {}),
        (["a"], {"b": 1}, {}),
        (["a"], {"a": -1}, {}),
        (["a"], {}, {"a": 1}),
        (["a"], {"a": True}, {}),
    ],
)
def test_invalid_classification_counts(labels, totals, correct):
    with pytest.raises(ValueError):
        classification_panel_score(required_labels=labels, totals=totals, correct=correct)
