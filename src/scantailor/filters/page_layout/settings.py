"""Settings for the Page Layout filter.

This module provides storage for per-page layout parameters.
"""

import threading
from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from typing import NamedTuple

from pydantic import BaseModel, Field, PrivateAttr

from scantailor.core.models import Margins, PageId
from scantailor.filters.page_layout.alignment import Alignment
from scantailor.filters.page_layout.guide import Guide
from scantailor.filters.page_layout.params import ContentRect, ContentSize, Params

MARGIN_SIDES: tuple[str, ...] = ("top", "bottom", "left", "right")


class ContentSizeUpdate(NamedTuple):
    """Outcome of :meth:`Settings.update_content_size_and_get_aggregate`."""

    params: Params
    """The page's parameters after the update."""
    aggregate_before: ContentSize
    """Aggregate hard size before the update."""
    aggregate_after: ContentSize
    """Aggregate hard size after the update."""

    @property
    def aggregate_changed(self) -> bool:
        """True if the update changed the aggregate size other pages align to."""
        return self.aggregate_before != self.aggregate_after


class Settings(BaseModel):
    """Thread-safe storage for per-page layout parameters.

    Each page can have associated layout parameters including margins,
    alignment, and content size. This class also calculates aggregate
    sizes across all aligned pages.

    The aggregate size can be frozen: it then stays at the size it had when it
    was frozen, whatever happens to the pages, until it is released.

    This class is thread-safe for concurrent access.
    """

    params: dict[PageId, Params] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _frozen_aggregate_mm: ContentSize | None = PrivateAttr(default=None)
    _held_aggregate_mm: ContentSize | None = PrivateAttr(default=None)
    _geometry_sources: dict[PageId, tuple[object, Params]] = PrivateAttr(
        default_factory=dict
    )
    """What a page's geometry was worked out from, and the parameters that left."""
    _geometry_updates: int = PrivateAttr(default=0)
    _left_out: frozenset[PageId] = PrivateAttr(default=frozenset())
    """Pages whose geometry is not stored, see :meth:`leave_out`."""
    _guides: tuple[Guide, ...] = PrivateAttr(default=())
    _middle_rect_shown: bool = PrivateAttr(default=True)

    def get_params(self, page_id: PageId) -> Params:
        """Get the parameters for a page.

        Args:
            page_id: The page to look up.

        Returns:
            The stored parameters, or default Params if not set.
        """
        with self._lock:
            return self.params.get(page_id, Params())

    def is_params_set(self, page_id: PageId) -> bool:
        """Check if parameters have been explicitly set for a page.

        Args:
            page_id: The page to check.

        Returns:
            True if parameters have been set, False otherwise.
        """
        with self._lock:
            return page_id in self.params

    def set_params(self, page_id: PageId, params: Params) -> None:
        """Set the parameters for a single page.

        Args:
            page_id: The page to set parameters for.
            params: The parameters to store.
        """
        with self._lock:
            self.params[page_id] = params

    def set_margins(self, page_id: PageId, margins: Margins) -> None:
        """Set just the margins for a page.

        Args:
            page_id: The page to set margins for.
            margins: The margins in millimeters.
        """
        with self._lock:
            existing = self.params.get(page_id, Params())
            self.params[page_id] = existing.with_margins(margins)

    def set_alignment(self, page_id: PageId, alignment: Alignment) -> None:
        """Set just the alignment for a page.

        Args:
            page_id: The page to set alignment for.
            alignment: The alignment settings.
        """
        with self._lock:
            existing = self.params.get(page_id, Params())
            self.params[page_id] = existing.with_alignment(alignment)

    def apply_params_to_pages(self, page_ids: Iterable[PageId], params: Params) -> None:
        """Set the parameters for multiple pages.

        Args:
            page_ids: The pages to set parameters for.
            params: The parameters to apply.
        """
        with self._lock:
            for page_id in page_ids:
                self.params[page_id] = params

    def apply_margins_to_pages(
        self,
        page_ids: Iterable[PageId],
        margins: Margins,
        sides: Collection[str] = MARGIN_SIDES,
    ) -> None:
        """Set the margins for multiple pages.

        Args:
            page_ids: The pages to set margins for.
            margins: The margins in millimeters.
            sides: Names of the sides taken from ``margins`` (``"top"``,
                ``"bottom"``, ``"left"``, ``"right"``); the other sides of each
                page keep their own value.
        """
        chosen = {
            side: getattr(margins, side) for side in MARGIN_SIDES if side in sides
        }
        with self._lock:
            for page_id in page_ids:
                existing = self.params.get(page_id, Params())
                merged = existing.hard_margins_mm.model_copy(update=chosen)
                self.params[page_id] = existing.with_margins(merged)

    def apply_alignment_to_pages(
        self, page_ids: Iterable[PageId], alignment: Alignment
    ) -> None:
        """Set the alignment for multiple pages.

        Args:
            page_ids: The pages to set alignment for.
            alignment: The alignment settings.
        """
        with self._lock:
            for page_id in page_ids:
                existing = self.params.get(page_id, Params())
                self.params[page_id] = existing.with_alignment(alignment)

    def clear(self) -> None:
        """Clear all stored parameters and release the frozen aggregate size."""
        with self._lock:
            self.params.clear()
            self._geometry_sources.clear()
            self._frozen_aggregate_mm = None

    def clear_page(self, page_id: PageId) -> None:
        """Clear the parameters for a specific page.

        Args:
            page_id: The page to clear parameters for.
        """
        with self._lock:
            self.params.pop(page_id, None)
            self._geometry_sources.pop(page_id, None)

    def get_aggregate_hard_size_mm(self) -> ContentSize:
        """Calculate the aggregate hard size across all aligned pages.

        This is the maximum width and height among all measured pages that
        participate in alignment (alignment.is_null is False), or the frozen
        size while the aggregate size is frozen.

        Returns:
            The aggregate size in millimeters.
        """
        with self._lock:
            return self._aggregate_hard_size_locked()

    def is_aggregate_hard_size_frozen(self) -> bool:
        """Return True while the aggregate hard size is held at a fixed value."""
        with self._lock:
            return self._frozen_aggregate_mm is not None

    def get_frozen_aggregate_hard_size_mm(self) -> ContentSize | None:
        """Return the size the aggregate is held at, or None when it is not frozen."""
        with self._lock:
            return self._frozen_aggregate_mm

    def restore_frozen_aggregate_hard_size_mm(self, size: ContentSize | None) -> None:
        """Hold the aggregate at a size saved earlier, or release it.

        Args:
            size: The size from :meth:`get_frozen_aggregate_hard_size_mm`; None
                releases.
        """
        with self._lock:
            self._frozen_aggregate_mm = size

    def set_aggregate_hard_size_frozen(self, frozen: bool) -> None:
        """Hold the aggregate hard size at its current value, or release it.

        Freezing keeps the size other pages are matched to from changing while
        pages are edited; freezing an already frozen aggregate keeps the size it
        was frozen at.

        Args:
            frozen: True to freeze at the current aggregate size, False to
                release and follow the pages again.
        """
        with self._lock:
            if not frozen:
                self._frozen_aggregate_mm = None
            elif self._frozen_aggregate_mm is None:
                self._frozen_aggregate_mm = self._computed_aggregate_locked()

    @contextmanager
    def hold_aggregate_hard_size(self) -> Iterator[None]:
        """Report the aggregate hard size as it is now for the length of a block.

        Each read otherwise goes through every page, which a pass that updates
        all pages and does not need the size would pay for page by page. This is
        apart from the freeze the user controls, which it does not change.

        Every thread reads the held size, so refresh whatever used it during the
        block. Blocks must not nest.
        """
        with self._lock:
            self._held_aggregate_mm = self._aggregate_hard_size_locked()
        try:
            yield
        finally:
            with self._lock:
                self._held_aggregate_mm = None

    @contextmanager
    def leave_out(self, pages: Iterable[PageId]) -> Iterator[None]:
        """Keep pages from counting for the aggregate hard size during a block.

        Their measured geometry is forgotten, and an update of it by any thread
        returns its result but stores nothing.

        Args:
            pages (Iterable[PageId]): The pages, such as those a running batch
                replaced and that other threads may still render.
        """
        with self._lock:
            outside = self._left_out
            self._left_out = outside | frozenset(pages)
            for page_id in self._left_out:
                self._forget_geometry_locked(page_id)
        try:
            yield
        finally:
            with self._lock:
                self._left_out = outside

    def get_guides(self) -> tuple[Guide, ...]:
        """Return the alignment guides, which belong to the project, not to a page."""
        with self._lock:
            return self._guides

    def set_guides(self, guides: Iterable[Guide]) -> None:
        """Replace the alignment guides.

        Args:
            guides: The guides to keep, in the order they were added.
        """
        with self._lock:
            self._guides = tuple(guides)

    def is_middle_rect_shown(self) -> bool:
        """Return True while the hard margins rectangle is shown in the view."""
        with self._lock:
            return self._middle_rect_shown

    def set_middle_rect_shown(self, shown: bool) -> None:
        """Show or hide the hard margins rectangle in the view.

        Args:
            shown: True to show it.
        """
        with self._lock:
            self._middle_rect_shown = shown

    def update_content_size_and_get_aggregate(
        self,
        page_id: PageId,
        page_rect: ContentRect,
        content_rect: ContentRect,
        content_size_mm: ContentSize,
        auto_margins_mm: Margins | None = None,
    ) -> ContentSizeUpdate:
        """Record a page's content geometry and read the aggregate size atomically.

        Other threads cannot change any page between the update and the
        aggregate reads, so the returned aggregate is the one that includes
        exactly this update. For a page that is left out nothing is stored, and
        both aggregates are without it.

        Args:
            page_id (PageId): Page to update; created with default layout
                parameters if unknown.
            page_rect (ContentRect): Page rectangle in pixels.
            content_rect (ContentRect): Content rectangle in pixels.
            content_size_mm (ContentSize): Content size in millimetres.
            auto_margins_mm (Margins | None): Hard margins to adopt when the page
                has auto margins enabled; ignored otherwise.

        Returns:
            ContentSizeUpdate: Page parameters after the update plus the
            aggregate hard size before and after it.
        """
        with self._lock:
            stores = page_id not in self._left_out
            existing = self.params.get(page_id)
            if (
                existing is not None
                and existing.auto_margins
                and auto_margins_mm is not None
            ):
                existing = existing.model_copy(
                    update={"hard_margins_mm": auto_margins_mm}
                )
                if stores:
                    self.params[page_id] = existing
            before = self._aggregate_hard_size_locked()
            params = (existing or Params()).model_copy(
                update={
                    "page_rect": page_rect,
                    "content_rect": content_rect,
                    "content_size_mm": content_size_mm,
                }
            )
            if not stores:
                return ContentSizeUpdate(params, before, before)
            self.params[page_id] = params
            self._geometry_updates += 1
            after = self._aggregate_hard_size_locked()
        return ContentSizeUpdate(params, before, after)

    @contextmanager
    def recording_geometry_source(
        self, page_id: PageId, source: object
    ) -> Iterator[None]:
        """Remember what the geometry a block stores for a page is worked out from.

        Nothing is remembered when another thread stored geometry during the
        block, because the page's may then come from an older source, nor for a
        page that is left out, as :meth:`leave_out` stores none.

        Args:
            page_id (PageId): The page whose geometry the block updates once.
            source (object): Everything that decides it besides the page's own
                parameters here, comparable by value and not changed afterwards.
        """
        with self._lock:
            before = self._geometry_updates
        yield
        with self._lock:
            if self._geometry_updates == before + 1 and page_id not in self._left_out:
                self._geometry_sources[page_id] = (source, self.params[page_id])

    def has_geometry_from(self, page_id: PageId, source: object) -> bool:
        """Tell whether updating a page's geometry again would change nothing.

        Args:
            page_id (PageId): The page to look up.
            source (object): As for :meth:`recording_geometry_source`.

        Returns:
            bool: True if the source is the recorded one and the page's
                parameters are still those the update left.
        """
        with self._lock:
            recorded = self._geometry_sources.get(page_id)
            return recorded is not None and recorded == (
                source,
                self.params.get(page_id),
            )

    def check_everything_defined(
        self, pages: Iterable[PageId], ignore: PageId | None = None
    ) -> bool:
        """Check that every page has a recorded content geometry.

        Output sizes depend on the largest aligned page, so none can be fixed
        until each page has been measured. A page counts as measured once a
        processing run recorded a page rectangle or a content size for it;
        editing only margins or alignment does not.

        Args:
            pages (Iterable[PageId]): The pages of the project.
            ignore (PageId | None): A page to leave out, typically the one about
                to be processed, which records its own geometry.

        Returns:
            bool: True if every page that is not ignored has been measured.
        """
        with self._lock:
            recorded = [self.params.get(page) for page in pages if page != ignore]
        return all(params is not None and params.is_measured() for params in recorded)

    def invalidate_content_size(self, page_id: PageId) -> None:
        """Forget a page's measured geometry, keeping its margins and alignment.

        The page then counts as unmeasured until a processing run records it
        again. Unknown pages are left alone.

        Args:
            page_id (PageId): The page to invalidate.
        """
        with self._lock:
            self._forget_geometry_locked(page_id)

    def _forget_geometry_locked(self, page_id: PageId) -> None:
        """Forget a page's measured geometry; the caller must hold the lock."""
        existing = self.params.get(page_id)
        if existing is None:
            return
        self.params[page_id] = existing.model_copy(
            update={
                "page_rect": ContentRect(),
                "content_rect": ContentRect(),
                "content_size_mm": ContentSize(),
            }
        )

    def _aggregate_hard_size_locked(self) -> ContentSize:
        """Aggregate hard size, frozen, held or neither; the caller holds the lock."""
        if self._frozen_aggregate_mm is not None:
            return self._frozen_aggregate_mm
        if self._held_aggregate_mm is not None:
            return self._held_aggregate_mm
        return self._computed_aggregate_locked()

    def _computed_aggregate_locked(self) -> ContentSize:
        """Aggregate hard size of the pages; the caller must hold the lock."""
        max_width = 0.0
        max_height = 0.0
        for params in self.params.values():
            if params.is_measured() and params.alignment.aligned_with_others():
                max_width = max(max_width, params.hard_width_mm())
                max_height = max(max_height, params.hard_height_mm())
        return ContentSize(width_mm=max_width, height_mm=max_height)

    def get_all_margins(self) -> dict[PageId, Margins]:
        """Get all stored margins.

        Returns:
            Dictionary mapping page IDs to their margins.
        """
        with self._lock:
            return {
                page_id: params.hard_margins_mm
                for page_id, params in self.params.items()
            }
