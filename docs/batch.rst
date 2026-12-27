Batch processing
################

.. screenshot:: stage_play_button
   :alt: The stage list with the play button on the selected Select Content row

:icon:`lucide/play` The play button on the selected stage runs every page up to
that stage. Its tooltip reads **Launch batch processing**.

Only a batch to Output writes files. A batch to an earlier stage measures each
page and stores the result in the project. A good way to work:

#. Batch to Select Content or Margins.
#. Check the thumbnails, starting with :ref:`the marked pages <pages-that-stand-out>`,
   and fix the ones that came out wrong.
#. Batch to Output to write every page.

The batch runs every page, not only the selected ones. A scan found to hold two
pages is written as two files.

The play button on a plugin step runs the batch to Output, then the plugin steps
from the first to that one, each on its own pages. The batch window has a row for each, with its progress.
See :doc:`plugins`.

Progress window
---------------

.. screenshot:: batch_progress
   :alt: The Batch processing window after four pages were written

A batch to Output has two phases. **Detecting** measures every page.
**Rendering** writes each page as a TIFF file in the output folder.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part
     - What it does
   * - Result list
     - One line per page, with the file written or the error. A failed page does
       not stop the batch. A page that a plugin fails on gets a line of
       its own, with the plugin's name and the reason.
   * - **System load**
     - How many pages run at once. See below.
   * - **Beep when finished**
     - Beeps when the batch completes.
   * - **Stop**
     - Starts no new pages. Pages already running finish.
   * - Summary
     - Pages written, failed, kept and not started.

While a batch runs, the stage options, the page view, page navigation and page
editing are locked.

How many pages run at once
--------------------------

With **Automatic** ticked, ScanTailor chooses the number from your processors.
Untick it and use the slider, or the :icon:`lucide/minus` minus and
:icon:`lucide/plus` plus buttons, to
set it yourself. Set it lower to keep the computer responsive during a batch.

ScanTailor never runs more pages than fit in memory, whatever the number.

``scantailor-cli run --workers 4 PROJECT`` sets the number on the command line.

.. _idle-workers:

Worker processes between batches
--------------------------------

The processes that handle the pages stay open after a batch, so the next one
starts sooner. They end after five minutes, when memory runs low, or when you
close the project. On macOS they always end with the batch.

To free the memory at once, turn off **Keep worker processes ready for the next
batch** in **Tools > Settings ... > Processing**.

.. _temporary-scans:

Temporary copies of the scans
-----------------------------

A batch to black and white output keeps a grey copy of each scan in a temporary
file between its two phases, so it decodes each scan once instead of twice.

* An A4 page at 300 dpi takes about 9 MB, and the copies of a whole book can be on
  disk at once.
* ScanTailor keeps 10 GiB of the disk free, and deletes the copies when the batch
  ends.
* Other user accounts cannot read the copies. An administrator can.

To turn this off, clear **Keep decoded scans in temporary files during a batch**
in **Tools > Settings ... > Processing**, or run ``scantailor-cli run
--no-temp-scans PROJECT``.

Output files
------------

Each page is a TIFF file named after its scan. The compression comes from
:doc:`settings`.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Case
     - Added to the name
   * - Two scans in different folders share a name
     - ``(1)``, ``(2)``
   * - A page of a multi-page file
     - ``_page0003``
   * - The halves of a split scan
     - ``_1L`` and ``_2R``, or ``_1R`` and ``_2L`` for right to left

.. _unchanged-pages:

Pages that have not changed
---------------------------

A batch to Output keeps a page's existing file when nothing would change it.
These render a page again:

* any change to its settings, at any stage;
* a new resolution from **Fix DPI**, or new TIFF compression;
* a replaced or edited scan;
* a deleted, replaced or edited output file.

After you update ScanTailor, the next batch may render every page again. To force
every page to render, delete the output files.

On the Output stage, a page that a batch would keep shows its output file. A
spinner over the page means it is rendering.

**File > Export PDF...** runs a batch on any page with no output yet. See
:doc:`export_pdf`.
