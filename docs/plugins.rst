Plugins
#######

A plugin adds a step that runs on the finished pages after the six stages. It is
Python code from you or someone else, and it runs in its own process with its own
packages.

A plugin's kind says what it takes and what it returns. ScanTailor runs one kind,
which takes a page and returns its words and where they are. See :doc:`ocr`.

Add a plugin
------------

A plugin is a folder with a ``plugin.py`` and a ``scantailor-plugin.json``. It has
the same access to your files as ScanTailor, so add only plugins you trust.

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
       ``plugin.py``. ScanTailor runs `uv <https://docs.astral.sh/uv>`_ when you
       enable the plugin. You need to install uv yourself.
   * - Use this Python or .venv folder
     - You have already set up an environment with the plugin's packages and
       ``scantailor-plugin`` in it.
   * - Use the Python that runs ScanTailor
     - The plugin needs no other packages. Shown only when ScanTailor runs from
       source.

Changes on this tab apply at once, also when you leave the dialog with Cancel.
**Remove** takes the plugin off the list and leaves its folder alone.

Test a plugin
-------------

.. screenshot:: settings_plugins
   :alt: The Plugins tab of the Settings dialog after a test that passed

**Test** runs the plugin on two sample pages. When a step fails, ScanTailor says
why below it and skips the steps after it.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Step
     - What it checks
   * - Files
     - The folder holds a plugin, and its manifest is valid.
   * - Imports
     - Every package the code imports is installed and declared.
   * - Start
     - The plugin starts and matches its manifest.
   * - Sample pages
     - It reads a page of text and a blank page, and every word lies on the page.
   * - PDF
     - The words it found can be read back from a PDF.

Command line
------------

These commands follow ``scantailor-cli``.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Command
     - What it does
   * - ``plugins add FOLDER --uv``
     - Adds a plugin. Use ``--python PATH`` or ``--app-python`` for another Python.
   * - ``plugins enable ID``
     - Installs its packages and lets it run. ``disable`` and ``remove`` undo it.
   * - ``plugins list``
     - Prints the added plugins.
   * - ``plugins check ID_OR_FOLDER``
     - Runs the same test as the dialog. ``--page IMAGE DESTINATION`` also
       draws the words found on a page of yours.

Write a plugin
--------------

A plugin is typed Python. It declares its settings as a class, and ScanTailor
draws a control for each one. A ``WordsPlugin`` marks one function with
``on_page``, which takes a page and returns its lines of words:

.. code-block:: python

   from typing import Annotated, Literal

   from pydantic import Field
   from scantailor_plugin import Box, Line, Page, PluginSettings, Word, WordsPlugin


   class Settings(PluginSettings):
       language: Literal["eng", "ara"] = "eng"
       min_confidence: Annotated[float, Field(ge=0, le=1)] = 0.6


   plugin = WordsPlugin(
       id="example-ocr", name="Example OCR", version="0.1.0", settings=Settings
   )


   @plugin.on_page
   def find_words(page: Page, settings: Settings) -> list[Line]:
       box = Box(left=10, top=10, right=90, bottom=30)
       return [Line(words=[Word(text="Hello", box=box)])]

The ``scantailor-plugin`` package holds these classes and the commands that write
the manifest and check the plugin. Install it from the ScanTailor repository:

.. code-block:: text

   pip install "scantailor-plugin @ git+https://github.com/adehad/py-scantailor#subdirectory=packages/scantailor-plugin"

After every change to the settings, name or version, write the manifest again:

.. code-block:: text

   python -m scantailor_plugin build FOLDER

The package's `README
<https://github.com/adehad/py-scantailor/tree/main/packages/scantailor-plugin>`_
lists the setting types and the other commands.

See :doc:`api/plugins` for the classes.
