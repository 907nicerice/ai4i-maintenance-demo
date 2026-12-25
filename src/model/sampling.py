"""Training-only uniform positive-class replication."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SamplingResult:
    selected_indices: np.ndarray
    info: dict[str, int]


def uniform_oversample_indices(
    y: np.ndarray,
    target_positive: int,
    random_state: int,
) -> SamplingResult:
    """Replicate positive rows as evenly as possible until the target is met."""

    y_array = np.asarray(y, dtype=int)
    positive_indices = np.flatnonzero(y_array == 1)
    original_positive = int(positive_indices.size)
    if original_positive == 0:
        raise ValueError("Cannot oversample a split without positive samples.")
    if original_positive >= target_positive:
        return SamplingResult(
            selected_indices=np.arange(y_array.size, dtype=int),
            info={
                "original_positive": original_positive,
                "added_positive": 0,
                "final_positive": original_positive,
                "min_copies_per_source": 1,
                "max_copies_per_source": 1,
            },
        )

    added = target_positive - original_positive
    base_copies, remainder = divmod(added, original_positive)
    rng = np.random.default_rng(random_state)
    extra_sources = (
        rng.choice(positive_indices, size=remainder, replace=False)
        if remainder
        else np.array([], dtype=int)
    )
    extra_set = set(int(index) for index in extra_sources)

    appended: list[int] = []
    for index in positive_indices:
        copies = base_copies + (1 if int(index) in extra_set else 0)
        appended.extend([int(index)] * copies)

    selected = np.concatenate(
        [
            np.arange(y_array.size, dtype=int),
            np.asarray(appended, dtype=int),
        ]
    )
    final_positive = int(y_array[selected].sum())
    if final_positive != target_positive:
        raise RuntimeError("Uniform oversampling produced the wrong count.")

    min_copies = 1 + base_copies
    max_copies = 1 + base_copies + (1 if remainder else 0)
    return SamplingResult(
        selected_indices=selected,
        info={
            "original_positive": original_positive,
            "added_positive": added,
            "final_positive": final_positive,
            "min_copies_per_source": min_copies,
            "max_copies_per_source": max_copies,
        },
    )
