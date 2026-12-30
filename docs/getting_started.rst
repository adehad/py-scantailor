Getting started
###############

The welcome screen
------------------

.. screenshot:: welcome
   :alt: The main window before a project is open

With no project open, the image area shows the welcome panel.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Item
     - What it does
   * - **New Project ...**
     - Starts a project. Same as **File > New Project ...**.
   * - **Open Project ...**
     - Opens a project file, which ends in ``.ScanTailor``.
   * - **Recent Projects**
     - Up to seven projects, newest first. Hover over a name to see its path.

The **File** menu has the same commands, plus **Open Recent**.

Creating a project
------------------

.. screenshot:: new_project
   :alt: The Project Files dialog with four pages added

Choose **File > New Project ...** (:kbd:`Ctrl+N`). If the open project has
unsaved changes, ScanTailor asks whether to save them first. The **Project Files**
dialog opens.

#. Choose the input folder. Its images and PDFs appear under **Files Not In
   Project**.
#. Select the scans and press :icon:`lucide/circle-arrow-right` the right arrow
   button. They move to **Files In Project**.
#. Choose an output folder, or leave it empty.
#. Tick the right to left box if the book reads that way.
#. Press **OK**.

You can also drop folders, PDFs and images on the dialog.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - **Input Directory**
     - The folder that holds your scans.
   * - **Output Directory**
     - The folder for the processed TIFF files. Empty means an ``out`` folder
       inside the input folder.
   * - **Files Not In Project**
     - :icon:`lucide/file` PDFs and :icon:`lucide/image` images (PNG, JPEG, TIFF,
       BMP, GIF) not yet in the project.
   * - **Add PDF...**
     - Adds a PDF from any folder. See :ref:`pdf-in-new-project`.
   * - :icon:`lucide/circle-arrow-right` Right arrow
     - Adds the selected files. For a PDF, it first asks which pages to take.
   * - :icon:`lucide/circle-arrow-left` Left arrow
     - Removes the selected files from the project.
   * - **Files In Project**
     - The files the project will hold, in natural file name order.
   * - **Right to left layout (for Hebrew and Arabic)**
     - Sets the reading direction. It decides the page order of a split scan.
       See :ref:`reverse-spread-order`.
   * - **Fix DPIs, even if they look OK**
     - Opens the Fix DPI dialog for every image. Use it when the files store a
       wrong resolution.

A multi-page TIFF adds each of its pages. If some files cannot be read, a window
lists them, and you can continue without them or cancel.

ScanTailor never changes your scans. It writes every result to the output folder.
It writes the project file only when you choose **File > Save Project**
(:kbd:`Ctrl+S`).

.. _fix-dpi:

Fixing resolution (DPI)
-----------------------

ScanTailor needs each scan's resolution to lay the page out at its real size.
Some files store none. Others store a wrong one, often 72 or 96, which makes an
A4 page come out as large as a poster and can take gigabytes of memory.

The Fix DPI dialog opens by itself when an image has no usable resolution or
comes out larger than A2. Cancelling it cancels the new project, the insert or the
opening. **Tools > Fix DPI ...** opens it for every page at any time.

.. screenshot:: fix_dpi
   :alt: The Fix DPI dialog on its All Pages tab with one page selected

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Part of the dialog
     - What it does
   * - **Need Fixing**
     - The images with no resolution or larger than A2.
   * - **All Pages**
     - Every image, with its resolution and the page size that gives.
   * - DPI preset
     - Custom, 300, 400, 600 or 1200. Fills the x and y fields.
   * - **Apply**
     - Gives the selected images the typed resolution.
   * - **Keep the DPI of pages larger than A2**
     - For posters, maps and other really large paper. ScanTailor stops asking
       about those pages.
   * - **OK**
     - Enabled once every image has a resolution and every large page is fixed
       or kept.

A value that looks wrong turns the field red, and its tooltip says why.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Warning
     - Condition
   * - Too small
     - Below 150 DPI.
   * - Too small for the pixel size
     - The page would be more than 500 mm along one side.

If x and y differ, ScanTailor treats the scan as if made at the smaller of the
two.

The status bar shows the current page's resolution, such as ``300 dpi``. A page
that differs from most others reads ``600 dpi (most pages 300 dpi)``.

The stage list
--------------

The stage list is beside the image. It shows the project's stages, and the options of
the selected one below. Stages run from top to bottom, except that Margins listed above
Deskew runs right after it. See :doc:`stages/index`.

A project from a newer version of ScanTailor can list a stage that this version does
not have, or a newer version of a stage it has, such as "Deskew, version 2". That stage
is greyed, and so are the stages that need its result. You cannot run them,
and their settings stay in the project when you save. All other stages work, but their
pictures do not show what the missing stage would change. A missing text recognition
greys only its own row, for example, but a newer Deskew also greys Select Content,
Margins and Output. Hover over a greyed row, or select it, to see which stage it waits for. When no
stage can run, ScanTailor says why in place of the image. See :ref:`newer-projects`.

Click the title of an options group to fold it. A :icon:`lucide/chevron-down`
down arrow means open, a :icon:`lucide/chevron-right` right arrow folded.
Groups stay as you left them.

.. _changing-the-stage-list:

Changing the stage list
~~~~~~~~~~~~~~~~~~~~~~~

A project keeps its own list. Select a stage to change its place or leave it out.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - To
     - Do this
   * - Move a stage
     - Drag its row, or click :icon:`lucide/chevron-up` :icon:`lucide/chevron-down` in
       place of its number (:kbd:`Alt+Up`, :kbd:`Alt+Down`). An arrow takes along the
       stages that have to stay on the same side. An orange arrow gives a worse result
       and a greyed one cannot move the stage. The tooltip says why.
   * - Leave a stage out
     - Click :icon:`lucide/minus` on its row, or press :kbd:`Delete`.
   * - Add a stage back
     - Click :icon:`lucide/plus` next to its name under **Left out**, at the end of the
       list. It goes where the other stages let it work best. Click the heading to fold
       the section away.
   * - Take a change back
     - Click **Undo** in the message at the bottom of the image, or press
       :kbd:`Ctrl+Z`. **Redo** makes the change again.

While you drag, a box shows what a drop would do. Release the button outside the list, or
press :kbd:`Esc`, to leave the row where it was.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Box
     - Meaning
   * - Red
     - The stages cannot run in this order. A drop puts the row back.
   * - Orange
     - The stages run, but a result gets worse. The message says which.
   * - Blue
     - The order works.

Leaving a stage out always asks first. So does any other change when pages may change, and
the question says how many. It counts from what the project stores, so fewer pages may
change than it says. The next batch to Output renders those pages again.
Until then their thumbnails are marked, see :ref:`page-marks`.

The settings of a stage you leave out stay in the project, and return with the stage.
That includes a stage from a newer version that this one cannot run.
Fix Orientation is the exception. Scans that are rotated or trimmed need it, so leaving it
out resets their rotation and trim. Without Output, nothing writes the pages.

Undo takes back the last change of the list only, and only until you edit something else,
start a batch or open another project.

Opening a project
-----------------

Choose **File > Open Project ...**, or pick a name from the welcome panel or
**File > Open Recent**. ScanTailor also opens ScanTailor Advanced project files.
Saving one replaces it with ScanTailor's own format.

These problems can stop the opening.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Problem
     - What opens
   * - The file has parts this version does not know
     - A question that lists them. See :ref:`newer-projects`.
   * - An image folder or the output folder has moved
     - The relinking dialog. See :ref:`relinking`.
   * - An image has no usable resolution
     - The Fix DPI dialog.

Cancelling any of them leaves the project closed.

.. _newer-projects:

Projects from a newer version
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A newer ScanTailor can store stages, settings and values that this one does not
know. ScanTailor lists them before it opens the project. **Open Anyway** leaves
the file as it is and works without those parts, with the default in place of an
unknown value. **Saving the project makes that permanent**, except for the stages
marked as kept. They stay in the file with their settings, and this version does not
run them. Auto-save is disabled until your first manual save. To keep everything, use
the version that wrote the project, or copy the file first.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - ``scantailor-cli`` command
     - With unknown parts in the project
   * - ``status``, ``options show``, ``export``
     - Logs the list and goes on.
   * - ``run``, ``options set``
     - Logs the list and stops if saving would lose a part. Add ``--force`` to go on
       and save without it. ``run`` always stops at a stage it does not have.

.. _open-project-argument:

Opening a project from outside
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Give the project file as the first argument:

.. code-block:: console

   ScanTailor book.ScanTailor

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Build
     - Double-clicking a ``.ScanTailor`` file
   * - Windows
     - Choose **Open with** on the file and pick ``ScanTailor.exe``.
   * - Linux AppImage
     - Works once a desktop integration tool, such as AppImageLauncher or Gear
       Lever, installs the AppImage.
   * - macOS
     - Works out of the box. If another program has claimed the type, choose
       **Open With**.

The command line tool ``scantailor-cli`` never opens a window.

Getting help in the program
---------------------------

Most options in the stage panels have an info button beside them. Hover over it,
or click it. Try this one, from **Deskew**:

**Top page edge (book scans)** :info:`Use the top page edge for deskew (recommended for book scans with dark background).`

**Help > User guide** (:kbd:`F1`) opens this guide.
