Opening and exporting PDF files
###############################

ScanTailor can make a project from the pages of a PDF, and write the processed
pages out as one PDF.

.. _pdf-in-new-project:

Bringing in a PDF
-----------------

.. screenshot:: open_pdf
   :alt: The Project Files dialog with a sample PDF selected and its Extract pages prompt

There are three ways to bring in a PDF.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Way in
     - What happens
   * - **File > Open PDF...**
     - Starts a new project from one PDF.
   * - A PDF in the input folder
     - The **Project Files** dialog lists it with its page count.
   * - :icon:`lucide/file` **Add PDF...**
     - Adds a PDF from any folder to the **Project Files** dialog.

Select the PDF and press :icon:`lucide/circle-arrow-right` the right arrow. The
**Extract pages** prompt asks what to render.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - **All** *n* **pages**
     - Renders every page.
   * - **Pages** ... **to** ...
     - Renders only this range.
   * - **Render at**
     - The resolution, from 72 to 1200 DPI. Higher keeps more detail and uses
       more memory.
   * - **Write to**
     - The folder for the rendered pages: the PDF's name with ``_pages`` added,
       next to the PDF.

ScanTailor saves each page there as a PNG and then treats it like a scan. If the
folder already holds rendered pages, it asks whether to use them or render again.

Export PDF
----------

**File > Export PDF...** writes every processed page into one PDF, each at its
real size.

.. important::

   After an update of ScanTailor, run a batch before exporting a PDF from older
   output. Otherwise the text layer can sit off the words on dewarped pages. See
   :ref:`unchanged-pages`.

.. screenshot:: export_pdf
   :alt: The question asked before export when some pages have no output

If some pages have no output yet, ScanTailor offers to process them. Choose
**File > Export PDF...** again when that batch finishes.

.. screenshot:: export_pdf_options
   :alt: The Export PDF dialog

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - What it does
   * - **Black and white pages**
     - JBIG2 or CCITT G4. Both keep every pixel.
   * - **JPEG quality**
     - Quality of grey and colour pages, from 1 to 100. Lower makes smaller,
       blurrier files.
   * - **Carry text layer**
     - Copies the text of the source PDF onto the pages, so the export can be
       searched. Needs the source PDF on disk.
   * - **Output file**
     - Where the PDF goes. **Browse...** picks another place.

The text layer is carried only for pages a batch has processed. It holds only the
words the output page shows. Words that were cropped away, that are on the other
half of a split spread, or that lie in a margin that **Fill margins** paints over
are left out. Text under a fill zone drawn by hand stays in the PDF. If covered
text must not be in the file, turn off **Carry text layer**.

When the project comes from exactly one PDF, still on disk, with the same number
of pages, the export also keeps its bookmarks and page labels.
