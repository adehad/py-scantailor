3. Deskew
#########

.. screenshot:: deskew_before deskew_after
   :alt: Deskew on a tilted page
   :captions: Before | After

Straightens pages that were scanned at a slight angle.

.. screenshot:: stage3_deskew
   :alt: Deskew with its angle dial and Deskew panel

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - What it does
   * - **Auto**
     - Finds the angle from the lines of text. After **Manual**, it goes back to
       the angle it found before, or finds a new one if the page has changed.
   * - **Manual**
     - Uses the angle you set. Typing an angle or dragging a handle on the dial
       switches to it.
   * - Angle box
     - The turn in degrees. Positive is counter-clockwise. It shows **?** while
       the angle is being found.
   * - **Top page edge (book scans)**
     - Finds the angle from the top edge of the page instead. For book scans with
       a dark surround and little text, such as a drawing.
   * - **Apply To ...**
     - Copies the angle and the oblique angle to other pages. A part on **Auto**
       stays **Auto**, so each page finds its own.

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - To turn the page by
     - Use
   * - 0.5°
     - :kbd:`Left`, :kbd:`Right`
   * - 0.1°
     - :kbd:`,` :kbd:`.` or :kbd:`Ctrl` + wheel
   * - 0.05°
     - :kbd:`Ctrl+Shift` + wheel

Oblique correction
==================

.. screenshot:: stage3_deskew_oblique
   :alt: Deskew with the oblique angle found by Oblique mode Auto

Some pages lean sideways: the text lines are level, but the margins slant. The
oblique correction shears such a page upright, by up to 5 degrees.

**Automatic oblique correction** is off by default, so new pages are only
rotated. Turn it on when the margins of every page lean the same way after the
rotation. **Oblique mode** has its own **Auto** and **Manual**, separate from the
rotation's, and **Auto** goes back to its earlier angle in the same way. In
**Manual**, set the angle in **Oblique** or drag the handles at the
top and bottom of the image.

**Auto** would rather miss a shear than add one. It leaves these at zero, so set
them by hand:

* pages with fewer than 8 lines, or few letters;
* ragged italics, handwriting, Hebrew and most Arabic type;
* pages whose two margins lean by very different amounts.
