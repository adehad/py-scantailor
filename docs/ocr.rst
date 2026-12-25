Recognising text
################

ScanTailor has no text recognition (OCR) of its own. A plugin adds it. The **OCR**
block under the six stages sends each output page to the plugin, shows the words
it found and puts them into the exported PDF as invisible text, so you can search
and copy it.

.. screenshot:: ocr_block
   :alt: The OCR block, with a box around each word of the page and the text below it

Recognise text
--------------

Add and enable a plugin first. See :doc:`plugins`. The stage list then has an
**Add OCR** row under **Plugins**. Click it and choose the plugin. The row is then
named **OCR**.

The project file stores the plugin's id and its settings, except those that name a
file, a folder or a program. ScanTailor keeps these on your computer, so a project
from someone else cannot choose a program to run. A project that uses a plugin you
don't have says so in the OCR block, with a button that opens the **Plugins** tab.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - Plugin box
     - The plugin this project uses, or **No OCR**.
   * - Recognise this page
     - Reads the page on screen, to try the settings. The page needs output first.
   * - Settings
     - The plugin's own settings. They apply to every page.
   * - Replace existing text
     - Also reads the pages that have text in their source PDF. Off by default, so
       those pages keep the text they came with.
   * - Play button on the row
     - Runs the batch up to Output, then reads every page. See :doc:`batch`.

The page shows a box around each word, and the text pane below it uses the same
colours. Point at a word to read it in the status bar.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Colour
     - How sure the plugin is
   * - Blue
     - 80% or more, or the plugin does not say.
   * - Amber
     - From 60% to 80%.
   * - Red
     - Below 60%.

ScanTailor saves the words in ``cache/ocr`` in the output folder. It reads a page
again only when its output file, the plugin's version or the settings change.

Export the text
---------------

When the project has a plugin, the Export PDF dialog shows **Recognise text with**
and the plugin's name. While it is ticked, the export reads the pages that are not
in the cache yet. A page the plugin fails on keeps the text of its source PDF, if
it has any. The status bar then says how many failed, and the log names them. See
:doc:`export_pdf`.

Some PDF readers order Arabic text wrongly when you copy it. Programs based on
Poppler misplace the spaces around numbers. Those based on MuPDF reorder digits,
brackets and some words with short vowels.

Command line
------------

``scantailor-cli run`` and ``scantailor-cli export pdf`` use the project's plugin.
Both print a JSON result that names the pages without text.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Option
     - What it does
   * - ``--ocr ID``
     - Uses this plugin for one command instead of the project's.
   * - ``--no-ocr``
     - Leaves OCR out of one command, for example when you don't have the project's
       plugin.
   * - ``--ocr-set NAME=VALUE``
     - Changes a setting for one command.
   * - ``--ocr-replace-text``
     - ``export pdf`` only. Does the same as **Replace existing text**.
