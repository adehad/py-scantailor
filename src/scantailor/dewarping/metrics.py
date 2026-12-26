"""What automatic dewarping found on a page, without the code that finds it."""

import math
from dataclasses import dataclass
from enum import Enum


class ModelOutcome(Enum):
    """Whether a page got an automatic model, and if not, why.

    NO_TEXT: neither text lines nor page edges were found.
    TOO_FEW_CURVES: fewer than two curves survived the tracers' filters.
    NO_PAIR: no pair of curves gives a workable dewarper.
    SPAN_TOO_SMALL: the chosen curves lie closer together than the minimum.
    LINES_DISAGREE: the model would not make the other lines visibly more level.
    """

    BUILT = "built"
    NO_TEXT = "no_text"
    TOO_FEW_CURVES = "too_few_curves"
    NO_PAIR = "no_pair"
    SPAN_TOO_SMALL = "span_too_small"
    LINES_DISAGREE = "lines_disagree"


@dataclass(frozen=True)
class DewarpMetrics:
    """What automatic dewarping found on a page.

    Attributes:
        lines_traced (int): Text lines the tracer found before its filters.
        lines_kept (int): Text lines left after the filters.
        edges_traced (int): Page edges found, 0 to 2.
        outcome (ModelOutcome): Whether a model was built, or why not.
        min_span_percent (float): The minimum span the page was held to.
        span_percent (float | None): Distance between the chosen curves as a
            percentage of the content height; None when no pair was chosen.
        top_from_edge (bool | None): True when the top curve is a page edge,
            False when it is a text line; None when no pair was chosen.
        bottom_from_edge (bool | None): The same for the bottom curve.
    """

    lines_traced: int
    lines_kept: int
    edges_traced: int
    outcome: ModelOutcome
    min_span_percent: float
    span_percent: float | None = None
    top_from_edge: bool | None = None
    bottom_from_edge: bool | None = None

    def describe(self) -> str:
        """Say in a sentence or two what was found and what became of it.

        Returns:
            str: Plain words for the Output stage's dewarping controls.
        """
        if self.outcome is ModelOutcome.NO_TEXT:
            return "No text lines or page edges found, so the page is left as is."
        found = (
            f"{self.lines_kept} of {self.lines_traced} lines kept, "
            f"{_edges(self.edges_traced)}"
        )
        if self.outcome is ModelOutcome.TOO_FEW_CURVES:
            return f"{found}: fewer than two curves, so the page is left as is."
        if self.outcome is ModelOutcome.NO_PAIR:
            return (
                f"{found}, but no pair of curves gives a usable model, "
                "so the page is left as is."
            )
        assert self.span_percent is not None
        span = f"Curves span {self.span_percent:.0f}% of the text"
        if self.outcome is ModelOutcome.SPAN_TOO_SMALL:
            return (
                f"{found}. {span}. Below the {self.min_span_percent:.0f}% minimum, "
                f"so the page is left as is; a minimum of "
                f"{math.floor(self.span_percent):.0f}% or less would try them."
            )
        if self.outcome is ModelOutcome.LINES_DISAGREE:
            return (
                f"{found}. {span}, but flattening the page by them would not make "
                "its other text lines more level, so the page is left as is."
            )
        return (
            f"{found}. {span}, top from {_source(self.top_from_edge)}, "
            f"bottom from {_source(self.bottom_from_edge)}."
        )


def _edges(count: int) -> str:
    if count == 0:
        return "no page edge"
    return f"{count} page edge" if count == 1 else f"{count} page edges"


def _source(from_edge: bool | None) -> str:
    return "the page edge" if from_edge else "a text line"
