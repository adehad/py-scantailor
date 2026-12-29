"""Parameters for Select Content filter."""

from typing import Any, Self

import numpy as np
from pydantic import BaseModel, Field

from .content_box import ContentBox, PageBox, PhysicalSize
from .dependencies import Dependencies
from .detection import ContentDetectionMode, PageDetectionMode
from .drawn_box import DrawnBox

DRAWING_FIELDS = frozenset({"content_drawing", "page_drawing"})
"""Fields that never change a picture by themselves.

The boxes a run works out from them do.
"""


class Params(BaseModel):
    """Per-page parameters for content and page detection.

    Stores both the detected/manual boxes and the detection modes. The boxes are
    in the view that
    :attr:`~scantailor.filters.select_content.dependencies.Dependencies.view_transform`
    names, or in the view of the next run when that is empty. A drawing holds what the
    user drew and counts only while its box is manual. When it is None, a manual box
    stands for its own drawing.
    """

    content_box: ContentBox = Field(default_factory=ContentBox)
    page_box: PageBox = Field(default_factory=PageBox)
    content_size_mm: PhysicalSize = Field(default_factory=PhysicalSize)
    content_detection_mode: ContentDetectionMode = ContentDetectionMode.AUTO
    page_detection_mode: PageDetectionMode = PageDetectionMode.DISABLED
    fine_tune_corners: bool = False
    dependencies: Dependencies = Field(default_factory=Dependencies)
    content_drawing: DrawnBox | None = None
    page_drawing: DrawnBox | None = None

    def is_content_auto(self) -> bool:
        """Return True if content detection is automatic."""
        return self.content_detection_mode == ContentDetectionMode.AUTO

    def is_content_manual(self) -> bool:
        """Return True if content is manually specified."""
        return self.content_detection_mode == ContentDetectionMode.MANUAL

    def is_content_disabled(self) -> bool:
        """Return True if content detection is disabled."""
        return self.content_detection_mode == ContentDetectionMode.DISABLED

    def is_page_auto(self) -> bool:
        """Return True if page detection is automatic."""
        return self.page_detection_mode == PageDetectionMode.AUTO

    def is_page_manual(self) -> bool:
        """Return True if page box is manually specified."""
        return self.page_detection_mode == PageDetectionMode.MANUAL

    def is_page_disabled(self) -> bool:
        """Return True if page detection is disabled (full image)."""
        return self.page_detection_mode == PageDetectionMode.DISABLED

    def with_content_box(
        self,
        box: ContentBox,
        mode: ContentDetectionMode | None = None,
    ) -> Self:
        """Return new params with updated content box, dropping its drawing."""
        return self.model_copy(
            update={
                "content_box": box,
                "content_drawing": None,
                "content_detection_mode": mode
                if mode is not None
                else self.content_detection_mode,
            }
        )

    def with_page_box(
        self,
        box: PageBox,
        mode: PageDetectionMode | None = None,
    ) -> Self:
        """Return new params with updated page box, dropping its drawing."""
        return self.model_copy(
            update={
                "page_box": box,
                "page_drawing": None,
                "page_detection_mode": mode
                if mode is not None
                else self.page_detection_mode,
            }
        )

    def in_view(self, view: list[list[float]]) -> Self:
        """Return the same boxes in another view of the scan.

        A drawing stays as it is, and its box is the smallest upright one around
        it. Boxes without a recorded view count as being in ``view`` already.
        When the view changes, the outline of the last run is dropped, so a run
        finds automatic boxes again.

        Args:
            view (list[list[float]]): 3x3 matrix from the source image's pixels to
                the view; nothing changes when it is empty.
        """
        stored = self.dependencies.view_transform
        if not view or stored == view:
            return self
        content, page = (
            drawn.placed_in(view) for drawn in (self.drawn_content(), self.drawn_page())
        )
        moved: dict[str, Any] = {"view_transform": view}
        update: dict[str, Any] = {
            "content_drawing": content if self.is_content_manual() else None,
            "page_drawing": page if self.is_page_manual() else None,
        }
        if stored:
            moved["rotated_page_outline"] = []
            matrix = np.asarray(view, dtype=np.float64)
            update["content_box"] = content.seen_in(matrix)
            update["page_box"] = PageBox(**page.seen_in(matrix).model_dump())
        update["dependencies"] = self.dependencies.model_copy(update=moved)
        return self.model_copy(update=update)

    def with_manual_content(
        self, box: ContentBox, view: list[list[float]] | None = None
    ) -> Self:
        """Return new params with a content box the user drew.

        Args:
            box (ContentBox): The box as drawn.
            view (list[list[float]] | None): The view it was drawn in, as for
                :meth:`in_view`; None for the stored one.
        """
        params = self.in_view(view or []).with_content_box(
            box, ContentDetectionMode.MANUAL
        )
        return params.model_copy(update={"content_drawing": params.drawn_content()})

    def with_manual_page(
        self, box: PageBox, view: list[list[float]] | None = None
    ) -> Self:
        """Return new params with a page box the user drew.

        Args:
            box (PageBox): The box as drawn.
            view (list[list[float]] | None): As for :meth:`with_manual_content`.
        """
        params = self.in_view(view or []).with_page_box(box, PageDetectionMode.MANUAL)
        return params.model_copy(update={"page_drawing": params.drawn_page()})

    def drawn_content(self) -> DrawnBox:
        """Return the content drawing, or the stored box as one if there is none."""
        return self.content_drawing or DrawnBox(
            box=self.content_box, view_transform=self.dependencies.view_transform
        )

    def drawn_page(self) -> DrawnBox:
        """Return the page drawing, or the stored box as one if there is none."""
        return self.page_drawing or DrawnBox(
            box=self.page_box.to_content_box(),
            view_transform=self.dependencies.view_transform,
        )

    def with_auto_content(self) -> Self:
        """Return new params with content detection set to AUTO."""
        return self.model_copy(
            update={"content_detection_mode": ContentDetectionMode.AUTO}
        )

    def with_auto_page(self) -> Self:
        """Return new params with page detection set to AUTO."""
        return self.model_copy(update={"page_detection_mode": PageDetectionMode.AUTO})

    def with_disabled_content(self) -> Self:
        """Return new params with content detection disabled."""
        return self.model_copy(
            update={"content_detection_mode": ContentDetectionMode.DISABLED}
        )

    def with_disabled_page(self) -> Self:
        """Return new params with page detection disabled."""
        return self.model_copy(
            update={"page_detection_mode": PageDetectionMode.DISABLED}
        )

    def with_fine_tune(self, enabled: bool) -> Self:
        """Return new params with fine-tune corners setting."""
        return self.model_copy(update={"fine_tune_corners": enabled})

    def ensure_content_within_page(self) -> Self:
        """Return new params with content box clipped to page box."""
        if self.page_box.is_empty():
            return self

        page_as_content = self.page_box.to_content_box()
        clipped = self.content_box.intersection(page_as_content)

        if clipped.is_empty() and not self.content_box.is_empty():
            # Content completely outside page - use page as content
            return self.model_copy(update={"content_box": page_as_content})

        return self.model_copy(update={"content_box": clipped})
