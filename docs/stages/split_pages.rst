2. Split Pages
##############

.. screenshot:: stage2_split_pages
   :alt: Split Pages with its Page Layout panel

Tells ScanTailor whether a scan holds one page or two facing pages.

Page layout
===========

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Layout
     - When to use it
   * - :icon:`custom/split-single-uncut` Single page
     - The scan holds one page and nothing else.
   * - :icon:`custom/split-right-page-plus-offcut` Single page with an offcut
     - The scanner caught the edge of the facing page. ScanTailor cuts it off.
   * - :icon:`lucide/book-open` Two pages
     - An open book with two pages on one scan.

The label under the buttons reads **Auto detected** while ScanTailor chooses the
layout. Pressing a layout button, or choosing one in **Change ...**, makes it
**Set manually**.

**Single page** keeps the settings of the two halves in the project. They return when
you choose **Two pages** again.

Auto detection looks for the spine or the white gap between two pages. Check
these pages by hand, since they can fool it:

* a picture, frame or ruled line that runs the height of the page;
* an ornamental title page with a frame;
* a scanner lid with labels or stripes as light as the paper.

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Symptom
     - Change to
   * - Two pages were treated as one, or the split runs through text
     - Two pages
   * - A strip of the facing page is left at the edge
     - Single page with an offcut
   * - A one-page scan was split in two
     - Single page

The Change dialog
=================

.. screenshot:: split_mode_dialog
   :alt: The Split Pages dialog with its mode, Apply cut and page choices

**Change ...** sets the layout for several pages at once.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part
     - What it does
   * - **Mode**
     - **Auto** detects the layout on each page. **Manual** fixes the chosen
       layout.
   * - **Apply cut**
     - With **Manual**, also copies this page's split lines.
   * - **Apply to**
     - Which pages get the choice, from **This page only** to **All pages**.

**Every other selected page** counts from the current page when it is selected.

The split line
==============

.. screenshot:: stage2_split_pages_tilted
   :alt: Split Pages with a tilted split line and a handle at each end

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - **Auto**
     - ScanTailor places the line each time it processes the page.
   * - **Manual**
     - Keeps the line where you dragged it.
   * - Drag a handle
     - Moves one end of the line, which tilts it. For a spine that is not
       upright.
   * - Drag the line
     - Moves it sideways without changing its tilt.

The tint on each side of the line shows where each page ends. The output cuts
along the same line, so a tilted line gives a tilted cut.

Removed halves
==============

.. screenshot:: stage2_split_pages_removed_half
   :alt: A split page whose left half was removed, tinted red with a trash button

A half removed from the project is tinted red, with :icon:`lucide/trash-2` a
button on it. Hover over the button to see :icon:`lucide/archive-restore` the
restore icon, and click it to bring the half back.
