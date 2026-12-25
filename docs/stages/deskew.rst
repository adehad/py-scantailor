3. Deskew
#########

.. screenshot:: stage3_deskew
   :alt: Deskew with its angle dial and Deskew panel

Straightens pages that were scanned at a slight angle. **Auto** finds the rotation
from the text lines, with the code in :mod:`scantailor.imageproc.skew_finder`.
**Manual** uses the angle you set.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - **Auto**
     - Detects the rotation from the lines of text on the page.
   * - **Manual**
     - Sets the rotation with the spin box, or by dragging the handles on the dial.
   * - Angle spin box
     - The rotation that straightens the page, in degrees. Positive turns the page
       counter-clockwise and negative turns it clockwise. Typing a value or dragging
       a handle switches the page to **Manual**, also while it is on **Auto**. It
       shows **?** until the page has an angle, which is before ScanTailor first
       processes it and while **Auto** detects it again.
   * - **Apply To ...**
     - Copies the angle to other pages. A page set to **Auto** is copied as **Auto**,
       so each page detects its own angle.

Top page edge
=============

By default **Auto** finds the angle from the lines of text. **Top page edge (book
scans)** makes it find the angle from the top edge of the page instead. The page
needs a dark surround that reaches the top of the scan. A page without one has no
visible edge, and its angle then comes from the lines of text.

Changing the box detects the angle again for the current page while its angle is
**Auto**. Other pages on **Auto** keep their angle until they are next processed, on
screen or in a batch, and are then detected again. Changing **Auto detect light content on dark background** in
**Tools > Settings** has the same effect on every page on **Auto**. Angles on **Manual**
never change.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Top page edge
     - When to use it
   * - Ticked
     - Book scans with a dark background around the page, where the page has no
       lines of text to measure, such as a drawing, a photograph or a page with
       one or two short words.
   * - Unticked
     - Ordinary text pages, where the lines of text give the angle.

Oblique correction
==================

.. screenshot:: stage3_deskew_oblique
   :alt: Deskew with the oblique angle found by Oblique mode Auto

A page can also lean sideways instead of turning, with its vertical edges slanted
while the text lines stay level. The oblique correction shears the page back after
the rotation, by up to 5 degrees either way. ScanTailor measures how far the left and
the right margin of the text lean, and corrects the page only if both lean. If they lean
by different amounts, it uses the angle halfway between them. On a page of centred lines
it follows the middles of the lines instead. Ragged text has one straight margin. Its
lean counts if the upright strokes of the letters lean by the same angle. The measuring
code is in :mod:`scantailor.filters.deskew.oblique`.

ScanTailor would rather miss a shear than add one, so set the angle by hand on the pages
that **Auto** leaves at zero although they lean:

- ragged text whose letters have no upright strokes to compare, such as italics,
  handwriting, Hebrew and most Arabic type,
- ragged text that leans by less than 0.6 degrees,
- ragged text scanned below 300 dpi, or enlarged from such a scan, where the strokes
  are too short to measure, and ragged text with too few letters,
- pages with fewer than 8 lines of text,
- pages whose margins lean by very different amounts,
- pages whose lines still slope after the rotation, so set the rotation first,
- a shear under 0.3 degrees, or one far over 5 degrees. **Auto** corrects by at most
  5 degrees.

Check ragged text in type of 24 point or more. In some fonts its strokes widen enough to
look slanted, and **Auto** can then shear an upright page whose straight margin drifts.

**Oblique mode** has its own **Auto** and **Manual** buttons, separate from the ones
for the rotation. Switching one never changes the other. In **Manual** mode, set the
angle with **Oblique** or drag the two handles on the arcs at the top and bottom of
the image. Typing a value or dragging a handle switches to **Manual**.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Setting
     - What it does
   * - Oblique **Auto**
     - Measures the oblique angle on each page from its text. Pages that are not
       processed yet are measured only when automatic oblique correction is on.
   * - Oblique **Manual**
     - Uses the angle you set, on every page it is copied to.
   * - **Automatic oblique correction**
     - Decides whether pages that have not been processed yet detect their oblique
       angle. Off by default, so a new page is only rotated. The same setting is in
       **Default Parameters**. Changing it also changes the current page while that
       page's rotation is **Auto**.

When to enable oblique correction
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Pages
     - Oblique correction
     - Why
   * - The vertical edges of the text block, the page edge or a ruled table lean the
       same way on every page, while the lines of text sit level after the rotation.
     - On
     - The pages are sheared, and the rotation cannot correct a shear.
   * - The only fault is the rotation.
     - Off
     - The rotation already corrects them.
   * - Little text, ragged italics or handwriting, vertical text or full-page pictures.
     - Set the angle by hand
     - These pages show neither two margins nor a margin and upright strokes to
       measure, so **Auto** leaves them at zero.

After you enable it, check a sample page and compare the text lines with the page
edges.

**Apply To ...** asks which parts to copy: **Deskew angle and mode** and **Oblique
angle and mode**. A part on **Auto** is copied as **Auto**, not as a number, so each
page detects its own angle.

Projects
========

ScanTailor Advanced projects store the oblique angle and mode with each page, next
to the rotation. The project file stores the rotation with the opposite sign to the
spin box, clockwise positive, as ScanTailor Advanced does, so a page reads the same
angle in both programs. The **Default Parameters** dialog and the log line for each
page show the angle with the same sign as the spin box. A project saved before the oblique correction existed opens with
no oblique correction on any page.
