Plugins
#######

A plugin adds a step after Output, the last of the :doc:`six stages
<stages/index>`. It is Python code that runs in its own process with its own packages.

ScanTailor runs one kind of plugin so far. It takes a page and returns its words and
where they are. See :doc:`ocr`.

.. _plugin-steps:

Use plugins in a project
------------------------

The **Plugins** heading below the six stages lists the steps of the open project.

#. Press the **+** button beside the heading.
#. Choose an enabled plugin. If yours is not listed, **Add a plugin from a folder ...**
   opens the settings.
#. Select the new row to see its settings.

.. screenshot:: add_plugin_step
   :alt: The dialog that adds a plugin step, with what each enabled plugin does

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - Run on this page
     - Tries the settings on the page on screen, or on all selected pages.
   * - Choose pages...
     - Limits the step to some pages.
   * - Remove this step
     - Takes the step and its settings out of the project.
   * - Play button on the row
     - Runs the batch up to Output, then the steps down to this one. See
       :doc:`batch`.
   * - Arrows on the row
     - Move the step up or down. You can also drag the row, or press **Alt+Up** and
       **Alt+Down**.

The steps run from top to bottom. An orange triangle marks a step whose plugin cannot
run. The reason is above its settings.

Limit a step to some pages
~~~~~~~~~~~~~~~~~~~~~~~~~~

To run a step only on some pages, such as the handwritten ones, select their
thumbnails, press **Choose pages...** and choose **Selected pages**. Pages you add to
the project later are not included.

While a step is selected, the thumbnails show its pages:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Thumbnail
     - Meaning
   * - Faded
     - The step does not use the page.
   * - Question mark
     - The step has not run on the page, or something changed since it did.
   * - Normal
     - The step has run on the page.

When a plugin runs again
~~~~~~~~~~~~~~~~~~~~~~~~

ScanTailor saves each result in ``cache/plugins`` in the output folder. It runs the
plugin on a page again when one of these changes:

* the page's output file
* a setting
* a file that a setting names, or a file directly inside a folder that it names
* the plugin's version, or a ``.py`` file or ``pyproject.toml`` directly in its folder

Files for the whole book
~~~~~~~~~~~~~~~~~~~~~~~~

A plugin can also write files for the whole book, such as its text. ScanTailor puts
them in ``plugins/<id>`` in the output folder after a batch or an export, and writes
them again when a result, the plugin or a setting changes.

If you edit one of these files, ScanTailor **keeps your version**. The new file goes
beside it, as in ``book-2.txt``, and the batch window names both.

Add a plugin
------------

A plugin is a folder with a ``plugin.py``. It has the same access to your files as
ScanTailor, so add only plugins you trust.

#. Open **Tools > Settings ...** and choose the **Plugins** tab.
#. Press **Add...** and choose the plugin's folder.
#. Choose the Python that runs it. See the table below.
#. Read the commands under **Runs these commands**, then tick **Enabled**. Nothing
   from the plugin runs before that, unless you press **Test**.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Python
     - When to use it
   * - Let uv install its packages
     - The plugin lists its packages in a ``pyproject.toml`` or at the top of
       ``plugin.py``. You need to install `uv <https://docs.astral.sh/uv>`_ yourself.
   * - Use this Python or .venv folder
     - You have set up an environment with the plugin's packages and
       ``scantailor-plugin``.
   * - Use the Python that runs ScanTailor
     - The plugin needs no other packages. Shown only when ScanTailor runs from
       source.

Changes on this tab apply at once, even if you then press **Cancel**. **Remove** takes
the plugin off the list and leaves its folder alone.

Some plugins need a program that you install yourself, such as Tesseract. The plugin
finds it, or has a setting for where it is. ScanTailor keeps the files, folders and
programs you choose **on this computer** and out of the project file. Someone who
opens your project chooses their own.

Test a plugin
-------------

**Test** runs the plugin on two sample pages. Press it after an update too, to see
the plugin's new settings.

.. screenshot:: settings_plugins
   :alt: The Plugins tab of the Settings dialog after a test that passed

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Step
     - What it checks
   * - Start
     - The plugin starts and says what it is.
   * - Settings
     - It accepts the settings.
   * - Sample pages
     - It reads a page of text and a blank page, and the middle of every word lies on
       the page. A box that crosses the page's edge gets a warning.
   * - Book files
     - It writes its files for the whole book. Only a plugin that has some gets this
       step.
   * - PDF
     - The words it found can be read back from a PDF.

Command line
------------

``scantailor-cli run`` and ``scantailor-cli export pdf`` run the project's steps.
These options change that for one command:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Option
     - What it does
   * - ``--plugin ID``
     - Runs this plugin instead of the project's steps. Repeat it for several. A
       plugin that is a step of the project keeps its settings and pages.
   * - ``--set ID.NAME=VALUE``
     - Changes a setting.
   * - ``--settings ID=FILE.json``
     - Reads settings from a file. ``--set`` wins over it.
   * - ``--no-plugins``
     - Runs none.

The JSON result names the pages a plugin found nothing on or failed on. When a plugin
does not start, both commands end with exit code 7. ``run`` still writes the pages.
``export pdf`` writes no PDF.

These commands manage the plugins on your computer:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - After ``scantailor-cli``
     - What it does
   * - ``plugins add FOLDER --uv``
     - Adds a plugin. Use ``--python PATH`` or ``--app-python`` for another Python.
   * - ``plugins enable ID_OR_FOLDER``
     - Installs its packages and lets it run. ``disable`` and ``remove`` undo it.
   * - ``plugins list``
     - Prints the added plugins and their settings.
   * - ``plugins check ID_OR_FOLDER``
     - Runs the same test as the dialog. ``--page IMAGE DESTINATION`` also
       draws the words found on a page of yours.

Write a plugin
--------------

Start from a plugin that works. This writes one, with a ``pyproject.toml`` and a test:

.. code-block:: text

   uv run --with "scantailor-plugin @ git+https://github.com/adehad/py-scantailor#subdirectory=packages/scantailor-plugin" python -m scantailor_plugin new my-ocr

Its ``plugin.py`` declares the settings as a typed class, and ScanTailor draws a control
for each one. ``on_page`` marks the function that takes a page and returns its lines of
words:

.. literalinclude:: ../packages/scantailor-plugin/src/scantailor_plugin/template/plugin.py
   :language: python

These classes are in the ``scantailor-plugin`` package. Its `README
<https://github.com/adehad/py-scantailor/tree/main/packages/scantailor-plugin>`_
lists the setting types, and :doc:`api/plugins` the classes. A relative path in a
setting starts in the plugin's folder.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Value
     - What to know
   * - ``Page.image``
     - The page's output file. ``width`` and ``height`` are in pixels.
   * - ``Page.number``
     - The page's place in the project, from 1. Pages the step does not use count too.
       When only the number changes, ScanTailor writes the files for the whole book
       again but does not call ``on_page``.
   * - ``Word.text``
     - One word, without spaces or control characters.
   * - ``Word.box``
     - Pixels from the top left corner of the page.
   * - ``Word.confidence``
     - How sure the plugin is, between 0 and 1. The status bar shows it.
   * - ``Line.words``
     - At least one word, in reading order. The first word of an Arabic line is the
       one on the right.

Try it on your own pages
~~~~~~~~~~~~~~~~~~~~~~~~

These commands do not need ScanTailor. Run them in the plugin's folder with ``uv run``
in front:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Command
     - What it does
   * - ``python -m scantailor_plugin run . PAGE.tif``
     - Prints the lines found on TIFF or PNG files, with the confidence of each word.
   * - ``python -m scantailor_plugin check .``
     - Runs every step of the **Test** button but the last.
   * - ``pyrefly check``
     - Finds misspelt names and wrong types without running anything.
   * - ``pytest``
     - Runs the plugin's own tests.

``run`` calls your functions in its own process, so ``breakpoint()`` and the debugger of
an editor work. An error shows its full traceback, and the next page still runs.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Option of ``run``
     - What it does
   * - ``--set NAME=VALUE``
     - Changes a setting. ``check`` has it too.
   * - ``--debug FOLDER``
     - Turns debug mode on and writes the images there.
   * - ``--book FOLDER``
     - Calls ``on_document`` after the last page. New files replace those of the same
       name.

When something goes wrong
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - In ScanTailor
     - What happens
   * - ``on_page`` raises an error
     - The page is reported with the place in your code, such as ``plugin.py:71 in
       find_words``, and the next page runs. The traceback is in the log.
   * - The plugin prints something
     - It goes to the log.
   * - A page takes longer than a minute
     - The log names the page. Nothing is stopped.

Mark a word with a colour
~~~~~~~~~~~~~~~~~~~~~~~~~

A plugin decides which words stand out, such as those it is unsure of. A word without
a colour gets a plain blue box:

.. code-block:: python

   from scantailor_plugin import Color

   Word(text="neat", box=box, confidence=0.45, color="error")
   Word(text="Anna", box=box, color=Color(light="#00695c", dark="#4db6ac"))

``"warning"`` and ``"error"`` follow the user's theme. For any other colour, give one
value for the light theme and one for the dark.

Write a file for the whole book
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``on_document`` marks a second function, which ScanTailor calls after ``on_page`` has
seen every page the step uses. Add it to the example above:

.. code-block:: python

   from pathlib import Path


   @plugin.on_document
   def write_book(
       pages: list[tuple[Page, list[Line]]], folder: Path, settings: Settings
   ) -> None:
       text = "\n".join(word.text for _, lines in pages for line in lines
                        for word in line.words)
       (folder / "book.txt").write_text(text, encoding="utf-8")

* ``pages`` is in book order. A page the plugin failed on has no lines. A page whose
  file cannot be read is left out.
* ``folder`` is empty. ScanTailor moves the files into the output folder afterwards.
  Paths to the pages stay valid if you write them relative to ``folder``.
* ScanTailor does not call the function when the plugin stopped before it had seen
  every page.

Show how it works
~~~~~~~~~~~~~~~~~

``page.debug_image`` names a PNG file for an image of a step, such as the page after
thresholding. It returns ``None`` outside debug mode, so a normal run skips the work:

.. code-block:: python

   if file := page.debug_image("threshold"):
       cv2.imwrite(str(file), ink)

.. screenshot:: plugin_debug
   :alt: The tabs of a plugin's debug images above the page, with the lines it found

Turn on **Tools > Debug Mode** and press **Run on this page**. Each image gets a tab
beside the page, even when the plugin fails. Debug mode ignores saved results.

Release a new version
~~~~~~~~~~~~~~~~~~~~~

Raise ``version`` when the plugin's results can change, so that ScanTailor reads each
page again. It cannot see a change in a subfolder or in an installed package.

Do not write logs or temporary files into a folder that a setting names, because
every change there also drops the saved results.

After you add or change a setting, press **Test** or run ``plugins enable`` again, so
that ScanTailor learns about it.

A project keeps the settings it was saved with. When a new version does not accept
one, ScanTailor uses the default and names the setting in the log.
