Settings and default parameters
###############################

**Tools > Settings ...** holds the options of the application.
**Tools > Default parameters ...** holds the values new projects start from.
**Tools > Units** sets the same Units value as the Settings dialog.

.. _portable-mode:

Portable mode
-------------

ScanTailor normally keeps its settings, profiles and logs in your user folders.
To keep them with the program instead, for example on a USB stick, create an
empty folder named ``config`` beside the ``ScanTailor`` executable. At the next
start, ScanTailor uses that folder for everything it stores:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Path in ``config``
     - What it holds
   * - ``settings.json``
     - The options of the Settings dialog and the selected profile.
   * - ``profiles``
     - Saved Default parameters profiles.
   * - ``ScanTailor/pyScanTailor.ini``
     - Window layout, recent projects and other remembered choices.
   * - ``logs``
     - Session logs and crash files. See :doc:`reporting_problems`.

ScanTailor checks for the folder only at start-up. If it cannot create files in
the folder, it logs a warning and uses the user folders. To carry existing
settings over, copy ``settings.json`` and the ``profiles`` folder into
``config`` from ``%APPDATA%\ScanTailor`` on Windows,
``~/Library/Application Support/ScanTailor`` on macOS or ``~/.config/scantailor``
on Linux. Running from source never uses portable mode. See
:mod:`scantailor.core.portable`.

Settings
--------

.. screenshot:: settings
   :alt: The Settings dialog

Changes take effect when you press OK. Cancel restores the colour scheme and
hover highlight that were in use before the dialog opened. Some options are
greyed out. This build does not act on them, so they keep their stored values.

.. list-table::
   :header-rows: 1
   :widths: 28 52 20

   * - Option
     - What it does
     - When to use it
   * - Accelerate user interface with OpenGL
     - Greyed out. This build has no OpenGL drawing path.
     - Not available.
   * - Auto-save the existing project
     - Saves the open project to its file about a minute after the first change
       since the last save. A project that was never saved has no file, so
       nothing is written. A save that falls due during a batch waits until the
       batch ends.
     - Turn on to keep the project file up to date while you work.
   * - Color scheme
     - Auto follows the operating system. Light and Dark fix the scheme. The
       change shows at once.
     - Light or Dark to fix one scheme. Auto to follow the system.
   * - Hover highlight
     - The fill behind an options group title or a panel divider under the
       pointer. Neutral is a light grey. Accent colour uses the selection blue.
     - Accent colour if the grey is hard to see on your screen.
   * - Units
     - The unit for every length on screen: pixels, millimetres, centimetres or
       inches. Same as **Tools > Units**.
     - The unit you read margins and sizes in.
   * - Language
     - The language of the menus and dialogs. Pressing OK switches the running
       program to it, and it is used again at the next start. Until you choose one,
       ScanTailor follows the system language.
     - When the system language is not the one you want to work in.
   * - Default zone creation mode
     - The shape of a new zone in the Output view: Polygonal, Lasso (freehand) or
       Rectangular. Keys Z, X and C switch it while editing.
     - Lasso for freehand outlines, Rectangular for boxes.
   * - Thumbnails: Quality
     - Smallest size, in pixels, at which a thumbnail picture is made. ScanTailor
       makes it larger when the thumbnail covers more pixels on your screen, as
       at 200% display scaling or after Ctrl++.
     - Leave it at 200. Raise it if you often enlarge the thumbnails and don't want
       to wait while they are drawn again. Higher values take more memory and time.
   * - Thumbnails: Size
     - Largest width of a thumbnail on screen, in pixels. The height follows a
       16:25 ratio. Ctrl++ and Ctrl+- change it in steps.
     - Smaller sizes fit more pages on screen.
   * - Single column thumbnail display
     - One column of thumbnails instead of several. The same as the column button
       in the thumbnail column.
     - For a narrow window or a large page preview.
   * - Show question on canceling multi page selection
     - Asks before a click or a move to another page replaces a selection of
       several pages with one page. Two halves of one image count as one. "Don't
       show this message again" in the question clears this box.
     - Clear it if you rarely select several pages by mistake.
   * - Saving: B&W compression
     - TIFF compression of black and white output: None, LZW, Deflate or CCITT G4.
     - CCITT G4 is the usual choice for black and white pages.
   * - Saving: Color compression
     - TIFF compression of grey and colour output: None, LZW, Deflate or JPEG.
       JPEG is lossy. The others keep every pixel. With them, ScanTailor writes a
       colour page of at most 256 colours, such as posterized output, as a palette
       image, smaller than 24-bit colour. If all of those colours are grey, it
       writes 8-bit grey. A page with transparency keeps 24-bit colour and its
       alpha channel.
     - LZW or Deflate for lossless files. JPEG only to save space.
   * - Auto detect light content on dark background
     - Deskew and Select Content check whether a page has light text on a dark
       background, and invert such a page before they detect on it. A page counts
       as light on dark when most of its area is darker than its own threshold;
       when a dark surround tips that count, only the areas with text are counted.
       On by default.
     - Leave it on. Turn it off only if a page with a large dark picture is taken
       for a dark page.
   * - Use auto detection at the output stage
     - Output also sets **Black on white mode** from the page, for pages where you
       have not set it yourself. Needs the option above.
     - Leave it on, so dark pages come out light on dark without setting each one.
   * - Keep worker processes ready for the next batch
     - The programs that process the pages stay open for up to five minutes after
       a batch, so the next batch starts sooner. See :ref:`idle-workers`. On by
       default.
     - Turn it off to have the memory back as soon as a batch ends.
   * - Keep decoded scans in temporary files during a batch
     - A batch reads each scan twice, first to measure the page and then to render
       it. With this option it keeps a gray copy in the temporary folder in
       between, for pages in **Black and White** mode, and saves the second
       decode. See :ref:`temporary-scans`. On by default.
     - Turn it off if a batch must not write copies of your scans to the
       temporary folder.
   * - Highlight the thumbnails of pages with high deviation
     - Marks the thumbnails of pages that stand out from the others with a red
       asterisk. The same as the **Highlight deviation** button in the thumbnail
       column. See :ref:`pages-that-stand-out`.
     - Leave on to find misdetected pages in a long book.
   * - Deskew, Select content and Margins: coefficient and threshold
     - How far a page must lie from the median of all pages to be marked at that
       stage. The coefficient counts standard deviations. The threshold is a
       percentage of the median. A page is marked only when it is further out
       than both. See :ref:`pages-that-stand-out`.
     - Raise the coefficient if too many pages are marked, lower it if an odd
       page is missed.

Default parameters
------------------

.. screenshot:: default_parameters
   :alt: The Default parameters dialog

The Default parameters dialog sets the values that a new project starts from. It
has the same sections as the stage options, so you can set the defaults of every
stage in one place. The units of the margins and sizes follow the Units setting.

How the defaults apply
~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Case
     - What happens
   * - New project
     - The program applies the selected profile to every page when it creates
       the project.
   * - Pages inserted later
     - The program applies the same profile to them as they are inserted.
   * - Pages rendered from a PDF
     - The program applies the same profile, and the resolution chosen in the
       **Extract pages** prompt becomes the output resolution. See
       :doc:`export_pdf`.
   * - Open project
     - Not changed. A saved project keeps the values it was saved with.

The program does not write a default that equals the factory value to the new
project. That stage then keeps detecting by itself. Deskew is set only when its
mode is Manual, because the stage would trust an automatic entry instead of
measuring the page.

Profiles
~~~~~~~~

The profile box at the top of the dialog chooses which set of defaults is used.

.. list-table::
   :header-rows: 1
   :widths: 20 55 25

   * - Profile
     - What it is
     - Can it be changed?
   * - Default
     - The factory values.
     - Read only.
   * - Source
     - Leaves the scan as it is: the pages are not split, deskewed, cropped or
       given margins, and the output uses the **Color / Grayscale** mode, so
       it is not turned into black and white.
     - Read only.
   * - A saved profile
     - Your own set of values, stored under the name you gave it. Save writes
       changes to it. Delete removes it.
     - Yes.
   * - Custom
     - Working values that are not saved yet. Type a name in the box and press
       Save to keep them as a profile.
     - Yes.

When you press OK, the selected profile becomes the one new projects use. Edits to
a saved profile apply to new projects at once, but the stored profile changes
only when you press Save. See :mod:`scantailor.core.default_params` and
:mod:`scantailor.core.default_params_profiles`.

Importing a ScanTailor Advanced profile
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Import...** reads a profile saved by ScanTailor Advanced, a ``.stp`` or
``.xml`` file. ScanTailor Advanced keeps them in the ``profiles`` folder of its
application data folder, or of its ``config`` folder in a portable install. The
dialog saves the profile under the file's name and selects it, so you can check
it before pressing OK. If a profile of that name exists, the dialog asks before
replacing it.

The import clamps values outside the ranges this program accepts, such as a
deskew angle beyond 45 degrees. ScanTailor Advanced does not save the Wolf
upper bound typed in its dialog, so a profile it wrote holds the default, 254.
Set the bound again after the import if you changed it there. See
:mod:`scantailor.core.xml_profile_import`.
