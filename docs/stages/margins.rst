5. Margins
##########

.. screenshot:: stage5_margins
   :alt: Margins with its Margins and Alignment panels

Sets the white space around the content, and gives the pages one size.

The view shows three rectangles. Blue is the content, green the hard margins
around it, and magenta the page size shared by the matched pages.

Margins
=======

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Control
     - What it does
   * - **Top**, **Bottom**, **Left**, **Right**
     - The margin on each side of the content, in the unit chosen in
       :doc:`../settings`.
   * - :icon:`lucide/link-2` Link
     - Keeps two opposite sides equal. A :icon:`lucide/link-2-off`
       broken link means unlinked.
   * - **Auto Margins**
     - Takes the margins from each page's own content, so the content keeps its
       place on the paper. Use it when the Page Box sets the page size.
   * - **Apply To ...**
     - Copies the margins to other pages. It asks which sides to copy.
   * - **Source DPI**
     - The resolution of the current page. **Fix all...** opens the Fix DPI
       dialog. See :ref:`fix-dpi`.

Drag a side of the green rectangle to set a margin.

.. screenshot:: stage5_margins_apply
   :alt: The Apply Margins dialog with the four sides to copy

Alignment
=========

.. screenshot:: stage5_margins_alignment
   :alt: The Alignment panel with its two mode lists and the grid of nine buttons

**Match size with other pages** gives every page the same size. The Alignment
panel decides where the content sits on a page that grows.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Control
     - What it does
   * - **Horizontal mode:**, **Vertical mode:**
     - **Auto** places the content by where it sat on the scan. **Manual** uses
       the grid. **Original** keeps its position.
   * - Grid of nine buttons
     - With **Manual**, puts the content in a corner, on an edge or
       :icon:`lucide/shrink` in the centre.
   * - **Apply To ...**
     - Copies the alignment and the match size setting to other pages.
   * - **Match size to all pages**
     - Turns on size matching for every page.
   * - **Lock aggregate size for matching**
     - Holds the shared size while you adjust single pages.

Use **Original** for a page that holds only a page number, so the number stays
where it was.

Moving the content
==================

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Drag the content with
     - Moves it
   * - :kbd:`Ctrl`
     - Up or down.
   * - :kbd:`Shift`
     - Left or right.
   * - :kbd:`Ctrl+Shift`
     - Both ways.

Guides
======

.. screenshot:: stage5_margins_guides
   :alt: Margins with a vertical and a horizontal guide as dashed lines

Right-click the view to add a horizontal or vertical guide, or to show a 10 mm
grid. Hold :kbd:`Ctrl+Alt` and drag a guide to move it. Double click the content
to snap it to the nearest guide.
