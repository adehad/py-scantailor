Working with pages
##################

.. screenshot:: thumbnails_sorting
   :alt: The thumbnail column with sorting paused

The thumbnail column lists the pages of the project. The buttons above it set the
order and the look of the list.

Fix Orientation and Split Pages work on whole scans, so a two-page spread has one
thumbnail there. From Deskew on, each page has its own.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Control
     - What it does
   * - Sort order list
     - Chooses the page order. Each stage has its own choices.
   * - :icon:`lucide/arrow-down-0-1` Sorting order
     - Reverses the order.
   * - :icon:`lucide/pause` Pause sorting
     - Holds the pages in **Natural order** while thumbnails refresh. Press
       :icon:`lucide/play` the play button to resume.
   * - :icon:`lucide/eye` Keep current page in view
     - Scrolls to the current page and follows it.
   * - :icon:`lucide/list-checks` Navigate through selected pages only
     - Limits previous and next page to the selection.
   * - :icon:`lucide/square-check-big` Multi page selection
     - A plain click adds or removes a page.
   * - :icon:`lucide/layout-grid` Single/multi column display
     - One column of thumbnails or several.
   * - :icon:`lucide/asterisk` Highlight deviation
     - Marks pages that stand out. See :ref:`pages-that-stand-out`.
   * - :icon:`lucide/zoom-in` :icon:`lucide/zoom-out` Magnify, diminish
     - Changes the thumbnail size (:kbd:`Ctrl++`, :kbd:`Ctrl+-`).
   * - :icon:`lucide/chevron-up` :icon:`lucide/chevron-down` Previous, next page
     - Moves one page.
   * - :icon:`lucide/square-arrow-right` Go To Page
     - Jumps to a page number (:kbd:`Ctrl+G`).

Keyboard
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Keys
     - What they do
   * - :kbd:`PgUp` or :kbd:`Q`, :kbd:`PgDown` or :kbd:`W`
     - Previous and next page. Add :kbd:`Shift` to stay within the selection.
   * - :kbd:`Home`, :kbd:`End`
     - First and last page.
   * - :kbd:`O` :kbd:`E` :kbd:`N` :kbd:`V` :kbd:`K` :kbd:`P`
     - Fix Orientation, Split Pages, Deskew, Select Content, Margins and Output,
       wherever they are in the stage list.
   * - :kbd:`Alt+Up`, :kbd:`Alt+Down`, :kbd:`Delete`
     - In the stage list, move the selected stage or leave it out. See
       :ref:`changing-the-stage-list`.
   * - :kbd:`Ctrl+Z`
     - Takes back the last change of the stage list.
   * - :kbd:`+`, :kbd:`-`, mouse wheel
     - Zoom the page view. :kbd:`0` fits it to the window.
   * - :kbd:`F5`
     - Reloads the current page.

Sort orders by stage
--------------------

Every stage offers **Natural order** first.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Stage
     - Other orders
   * - Fix Orientation
     - None. :icon:`lucide/pause` Pause sorting stays, greyed out.
   * - Split Pages
     - By split type.
   * - Deskew
     - By how far the angle is from the median, largest first.
   * - Select Content
     - By width, by height, or by how far the content size is from the median.
   * - Margins
     - By width, by height, or by how far the margins are from the median.
   * - Output
     - By completeness. Pages that are up to date come first, then those out of date, then
       those no batch has written.

.. _page-marks:

Which pages to process
----------------------

A mark on a thumbnail says that the shown stage has to run for the page.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Mark
     - Meaning
   * - :icon:`lucide/clock` Violet clock
     - The stage has not processed the page yet, so the thumbnail is a guess. At Output, no
       batch has written the page.
   * - :icon:`lucide/refresh-cw` Orange arrows
     - The result is out of date. Something it depends on has changed, such as the angle of
       the page, an option or the order of the stages.

.. screenshot:: thumbnails_incomplete
   :alt: Thumbnails at Output before the first batch, marked with a clock

.. screenshot:: thumbnails_out_of_date
   :alt: Thumbnails at Output, with orange arrows on a page changed after the batch

To process the marked pages, launch batch processing at this stage with its
:icon:`lucide/play` play button. Above Output, ScanTailor also processes the pages
you scroll to, and their marks go by themselves. Taking a change back takes its marks back.

At Output, the marks also follow the files on disk:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - What happened to the files
     - Mark
   * - The page's output file is gone
     - :icon:`lucide/clock` Violet clock
   * - An output file was edited, or another file of a split output is gone
     - :icon:`lucide/refresh-cw` Orange arrows
   * - The scan was replaced
     - :icon:`lucide/refresh-cw` Orange arrows
   * - The scan cannot be found
     - None. The page shows a warning, see :ref:`relinking`.

ScanTailor looks at the files when you open Output, when you come back from another
program and after a batch.

What the thumbnails show
------------------------

Each thumbnail shows the page as the current stage leaves it.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Stage
     - Drawn over the thumbnail
   * - Split Pages
     - The split lines. A removed half is tinted red.
   * - Deskew
     - A grid, to judge whether the text is level.
   * - Select Content
     - The content box, and the page box when page detection is on.
   * - Margins
     - The margins. Purple marks a page matched to the others' size, blue a page
       at its own size.

ScanTailor keeps the thumbnails in ``cache/thumbs`` inside the output folder.
That folder is safe to delete.

.. _pages-that-stand-out:

Pages that stand out
--------------------

On Deskew, Select Content and Margins, a red asterisk marks a page whose result is
far from the other pages'. A wrong detection usually shows up this way, so after a
batch, look at the marked pages first.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Stage
     - What is compared
   * - Deskew
     - The angle.
   * - Select Content
     - The diagonal of the content box. An empty box is always marked.
   * - Margins
     - The diagonal of the hard margins.

A page is marked when it is further from the median than the stage's coefficient
times the spread of all pages. A smaller coefficient marks more pages. The
defaults are 1.5 for Deskew and 0.35 for the other two, and **Tools > Settings**
changes them. Nothing is marked until three pages have been processed.

.. _selecting-several-pages:

Selecting several pages
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Action
     - What it selects
   * - Click
     - Only that page.
   * - :kbd:`Ctrl` + click
     - Adds or removes one page.
   * - :kbd:`Shift` + click
     - Every page from the current one to the clicked one.
   * - Drag from a page
     - Every page the rectangle touches.
   * - :kbd:`Ctrl` + drag over empty space
     - Adds every page the rectangle touches.

Moving to another page with the navigation buttons or keys selects only that page.
If several were selected, ScanTailor asks first.

Insert, remove and add pages
----------------------------

Right-click a thumbnail to insert or remove pages. Right-click the empty space
after the last page to add pages at the end.

.. screenshot:: thumbnail_menu
   :alt: The menu of a page thumbnail

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Menu entry
     - What it does
   * - :icon:`custom/insert-before` Insert before ...
     - Inserts the chosen images before this page.
   * - :icon:`custom/insert-after` Insert after ...
     - Inserts the chosen images after this page.
   * - :icon:`custom/insert-here` Insert here ...
     - On the empty space, adds the images at the end.
   * - :icon:`lucide/trash-2` Remove from project ...
     - Removes the selected pages after asking. Your scans are never deleted.

.. screenshot:: remove_pages
   :alt: The removal confirmation with Remove output files too ticked

**Remove output files too** also deletes the pages' output files. Untick it to
keep them.

**File > Add Files...** adds images at the end. Images already in the project are
skipped. You cannot insert or remove pages while a batch runs.

.. _reverse-spread-order:

Reversing the order of two-page spreads
---------------------------------------

.. screenshot:: tools_menu
   :alt: The Tools menu with Reverse two-page spread order

:icon:`custom/swap-pages` **Tools > Reverse two-page spread order** swaps the two
halves of every split scan. Use it when the book reads right to left but the
project was made left to right, or the other way round. Output files already
written are renamed to match.

.. _relinking:

Missing folders and relinking
-----------------------------

.. screenshot:: relinking
   :alt: The Relinking dialog with the folder of the sample pages selected

If a scan folder or the output folder has moved, the **Relinking** dialog opens
with the project. **Tools > Relinking ...** opens it at any time.

#. Select a missing folder in the list.
#. Click the part of its path that changed, and choose the new folder.
#. Press **OK**, then save the project.

Relinking a folder also relinks the folders below it. :icon:`lucide/undo-2`
**Undo** reverts the last change.

Pages that cannot be loaded
~~~~~~~~~~~~~~~~~~~~~~~~~~~

If a page's scan cannot be read, a warning naming the file takes the place of the
page.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Cause
     - What to do
   * - The file is missing
     - Click the **Relinking Tool** link.
   * - The file is damaged or unsupported
     - Replace the file, or remove the page.

You can replace a scan with a new file of the same name, such as a rescan.
ScanTailor picks up its new size the next time it reads the file. Save the project
to keep it.
