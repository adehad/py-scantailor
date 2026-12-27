Recognising text
################

ScanTailor gets text recognition (OCR) from a plugin, such as one that runs
Tesseract. The plugin finds the words, and ScanTailor puts them into the exported PDF
as invisible text that you can search and copy.

.. screenshot:: plugin_step
   :alt: A plugin step, with a box around each word of the page and the text below it

:doc:`plugins` explains how to add the plugin to a project. Its own documentation
describes its settings and the colours it uses.

Check the words
---------------

Select the step and press **Run on this page**. The page needs output first. Each
word then has a box, and the text is in the pane below.

* Click a box to select its word in the text.
* Click a word in the text to mark its box. The page scrolls to it.
* Point at a box to read the word in the status bar, and how sure the plugin is.

Export the text
---------------

:doc:`export_pdf` puts the words into the PDF. It runs the plugin first on pages it
has not read yet.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Page
     - Text in the PDF
   * - The plugin found words
     - Its words. They **replace** the text of the source PDF.
   * - The plugin found nothing, or failed
     - The text of the source PDF, if it has any.
   * - Two steps found words
     - The words of the later step.
   * - The step does not use the page
     - The words of an earlier step, or else the text of the source PDF.

Right-to-left text
~~~~~~~~~~~~~~~~~~

The PDF holds right-to-left text, such as Arabic or Hebrew, in the correct order.
Some PDF programs still copy parts of it wrongly:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - The program uses
     - What it can get wrong
   * - PDFium, such as Chrome
     - Nothing known.
   * - MuPDF
     - Brackets, vowel marks, digits inside a word, and the order of two
       neighbouring words of two letters.
   * - Poppler
     - Brackets, and the space after a number.
