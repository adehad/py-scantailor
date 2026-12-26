6. Output
#########

.. screenshot:: stage6_output
   :alt: Output with its Output Resolution, Mode and Options panels

Makes the final page images. This page covers the resolution, the mode and the
general options. Three more pages cover the rest of the stage:

* :doc:`black_and_white`, for binarization and despeckling;
* :doc:`zones`, for pictures, picture zones and fill zones;
* :doc:`dewarping`, for curved pages.

Output resolution
=================

**DPI:** sets the resolution of the output files, from 72 to 1200. A higher value
makes larger files.

Mode
====

.. screenshot:: mode_black_and_white mode_color mode_mixed
   :alt: The same page in output mode
   :captions: Black and White | Color / Grayscale | Mixed

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Mode
     - When to use it
   * - :icon:`lucide/contrast` **Black and White**
     - Text-only books. Smallest files and sharp text.
   * - :icon:`lucide/palette` **Color / Grayscale**
     - Colour plates, photographs, or paper that is not white.
   * - :icon:`custom/colour-mode-mixed` **Mixed**
     - Text and pictures on one page. The text becomes black and white and the
       pictures keep their colour.

Options
=======

.. screenshot:: stage6_output_options
   :alt: The Options panel of the Output stage

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - What it does
   * - **Fill margins**
     - Paints everything outside the content box with the filling colour.
   * - **Fill offcut**
     - Paints everything outside the page outline, such as the edge of the
       facing page.
   * - **Fill outside page box**
     - Fills the whole output page rectangle instead. It excludes **Fill offcut**.
   * - **Equalize illumination**
     - Evens out uneven lighting, such as a shadow near the binding, before
       binarizing.
   * - **Equalize illumination (color)**
     - The same for colour and grey output, and for the pictures of a mixed page.
       Can dull large dark areas.
   * - **Savitzky-Golay smoothing**
     - Smooths letter edges before binarizing.
   * - **Morphological smoothing**
     - Removes one-pixel bumps and holes along letter edges.
   * - **Wiener coefficient:**, **Wiener window:**
     - A noise filter that smooths grain but keeps edges. 0 turns it off.
   * - **Filling color:**
     - The colour of filled areas. Hidden in **Black and White**.

More options
============

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Panel
     - What it does
   * - **Splitting**
     - In **Mixed**, also saves the page as a text foreground and a picture
       background, for compact PDFs.
   * - **Color segmentation**
     - **Segment colors** keeps red or blue ink in a few flat colours.
   * - **Posterization**
     - **Posterize** reduces the number of colours.

Processing
==========

**Black on white mode** is ticked for dark text on light paper. Untick it for
light text on a dark background. Output then processes the page inverted and
keeps it light on dark.

With **Use auto detection at the output stage** on in :doc:`../settings`, Output
sets this box itself, until you change it on a page.

The view tabs
=============

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Tab
     - Keys
     - Shows
   * - :icon:`lucide/eye` **Output**
     - :kbd:`Ctrl+1`
     - The finished page.
   * - :icon:`lucide/image` **Picture Zones**
     - :kbd:`Ctrl+2`
     - The pictures of a mixed page. See :doc:`zones`.
   * - :icon:`lucide/paint-bucket` **Fill Zones**
     - :kbd:`Ctrl+3`
     - The finished page, with fill zones. See :doc:`zones`.
   * - :icon:`custom/dewarp-grid` **Dewarping**
     - :kbd:`Ctrl+4`
     - The page before dewarping, with its grid. See :doc:`dewarping`.
   * - :icon:`lucide/wand-sparkles` **Despeckling**
     - :kbd:`Ctrl+5`
     - The specks to remove. See :doc:`black_and_white`.

Right-click the Output, Picture Zones or Fill Zones tab for
:icon:`lucide/crosshair` **Show guides**, a cross through the centre, and
:icon:`lucide/layout-grid` **Show grid**, a line every 10 mm.

When the stage says pages are not ready
=======================================

Output needs every page's content size. When it reports that pages are not ready,
run a batch first. See :doc:`../batch`.
