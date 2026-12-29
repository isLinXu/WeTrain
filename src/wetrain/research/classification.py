"""Classification validation with explicit target-label support."""

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any


def classification_panel_score(
    *, required_labels: Sequence[str], totals: Mapping[str, int], correct: Mapping[str, int]
) -> dict[str, Any]:
    """Report accuracy and macro recall; withhold macro recall when a target label is absent.

    Omitted counts are zero. The mappings must only contain labels in the declared task.
    """
    labels = tuple(required_labels)
    if (
        isinstance(required_labels, (str, bytes))
        or not labels
        or any(not isinstance(k, str) or not k.strip() for k in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("required_labels must contain distinct non-empty names")
    if (set(totals) | set(correct)) - set(labels):
        raise ValueError("Counts contain labels outside the declared classification task")
    recalls = {}
    for k in labels:
        n, hits = totals.get(k, 0), correct.get(k, 0)
        if type(n) is not int or type(hits) is not int or not 0 <= hits <= n:
            raise ValueError(f"Invalid classification counts for {k!r}")
        if n:
            recalls[k] = hits / n
    missing = [k for k in labels if k not in recalls]
    count = sum(totals.values())
    return dict(
        count=count,
        accuracy=sum(correct.values()) / count if count else None,
        recalls=recalls,
        missing_labels=missing,
        balanced_accuracy=None if missing else mean(recalls.values()),
    )
