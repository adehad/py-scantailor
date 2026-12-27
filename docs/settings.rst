Settings and default parameters
###############################

**Tools > Settings ...** holds the options of the program.
**Tools > Default parameters ...** holds the values new projects start from.

Settings
--------

.. screenshot:: settings
   :alt: The Settings dialog

Changes take effect when you press **OK**.

General tab
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - What it does
   * - **Accelerate user interface with OpenGL**
     - Greyed out. This build does not draw with OpenGL.
   * - **Auto-save the existing project**
     - Saves the project about a minute after a change. A project never saved has
       no file to save to.
   * - **Color Scheme**
     - Auto follows the system. Light and Dark fix the scheme.
   * - **Hover highlight**
     - The fill under the pointer on group titles. Try Accent colour if the grey
       is hard to see.
   * - **Units**
     - Pixels, millimetres, centimetres or inches, for every length on screen.
       **Tools > Units** sets it too.
   * - **Language**
     - The language of menus and dialogs. Until you choose, ScanTailor follows the
       system.
   * - **Default zone creation mode**
     - The shape of a new zone on the Output stage. See :doc:`stages/zones`.
   * - **Quality**
     - The smallest pixel size a thumbnail is made at. Raise it if you often
       enlarge thumbnails.
   * - **Size**
     - The width of a thumbnail on screen.
   * - **Single column thumbnail display**
     - One column of thumbnails instead of several.
   * - **Show question on canceling multi page selection**
     - Asks before a move to another page drops a selection of several pages.
   * - **B&W Compression**
     - TIFF compression of black and white pages. CCITT G4 is the usual choice.
   * - **Color Compression**
     - TIFF compression of grey and colour pages. JPEG is lossy and smallest. The
       others keep every pixel.

Processing tab
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - What it does
   * - **Auto detect light content on dark background**
     - Finds pages with light text on a dark background. Turn it off if a page
       with a large dark picture is taken for one.
   * - **Use auto detection at the output stage**
     - Output then sets **Black on white mode** by itself on pages you have not
       set. Needs the option above.
   * - **Highlight the thumbnails of pages with high deviation**
     - Marks pages that stand out. See :ref:`pages-that-stand-out`.
   * - **Deskew**, **Select content**, **Margins**
     - Coefficient and threshold for marking at each stage. Raise the coefficient
       if too many pages are marked.
   * - **Keep worker processes ready for the next batch**
     - The next batch starts sooner. Turn it off to free the memory as soon as a
       batch ends. See :ref:`idle-workers`.
   * - **Keep decoded scans in temporary files during a batch**
     - Saves decoding each scan twice. See :ref:`temporary-scans`.

.. _portable-mode:

Portable mode
-------------

ScanTailor keeps its settings, profiles and logs in your user folders. To keep
them with the program instead, for example on a USB stick, create an empty folder
named ``config`` beside the ``ScanTailor`` executable. ScanTailor uses it from the
next start.

To carry your settings over, copy ``settings.json`` and the ``profiles`` folder
into ``config``. They are in:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - System
     - Folder
   * - Windows
     - ``%APPDATA%\ScanTailor``
   * - macOS
     - ``~/Library/Application Support/ScanTailor``
   * - Linux
     - ``~/.config/scantailor``

Portable mode does not work with the AppImage, because it runs from a read-only
folder.

The **Plugins** tab adds, enables and tests plugins. Its changes apply at once. See
:doc:`plugins`.

Default parameters
------------------

.. screenshot:: default_parameters
   :alt: The Default parameters dialog

This dialog sets the values a new project starts from. It has the same sections as
the stage panels.

The selected profile applies to a new project, to pages inserted later and to
pages taken from a PDF. A project you open keeps its own values.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Profile
     - What it is
   * - Default
     - The factory values. Read only.
   * - Source
     - Leaves scans as they are: no split, deskew, crop or margins, and colour
       output. Read only.
   * - A saved profile
     - Your own values. **Save** stores changes, **Delete** removes it.
   * - Custom
     - Values not saved yet. Type a name and press **Save** to keep them.

When you press **OK**, the selected profile becomes the one new projects use.

Importing a ScanTailor Advanced profile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Import...** reads a ScanTailor Advanced profile, a ``.stp`` or ``.xml`` file. It
saves the profile under the file's name and selects it, so you can check it before
pressing **OK**.

ScanTailor Advanced does not save the Wolf upper bound in its profiles. Set it
again after the import if you changed it there.
