Dewarping
#########

.. screenshot:: dewarp_before dewarp_after
   :alt: Dewarping on a page with curved lines
   :captions: Before | After

Dewarping straightens text lines that curve near the binding of a book. Its panel
is on the :doc:`output` stage.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Mode
     - When to use it
   * - **Off**
     - Loose sheets and pages that lay flat on the glass.
   * - **Auto**
     - Pages with many full lines of text. ScanTailor finds the curve itself.
   * - **Manual**
     - When **Auto** gets a page wrong. You set the curves on the Dewarping tab.
   * - **Marginal**
     - Pages with little text but a curved top and bottom edge. Straightens only
       the strip next to the binding.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - What it does
   * - **Minimum span (%):**
     - Leaves the page as it is when the two curves found lie closer together
       than this share of the content height. The default is 40. 0 turns it off.
   * - **Post-deskew**
     - After **Manual** or **Marginal**, turns the page once more to level the
       text.
   * - **Depth perception**
     - How far the page curves toward the camera, from 1 to 3. The slider shows
       while the Dewarping tab is open.

What Auto found
===============

.. screenshot:: stage6_dewarping_metrics
   :alt: The Dewarping panel with the minimum span and what auto dewarping found

After the page renders, the panel says what **Auto** found, for example "2 of 33
lines kept, no page edge. Curves span 7% of the text. Below the 40% minimum, so
the page is left as is". It names how many text lines and page edges it used, how
far apart the curves are, and why a page was left flat.

If a page you expected to be straightened was left flat, try **Manual**, or a
lower **Minimum span (%):**.

The grid
========

.. screenshot:: stage6_tab_dewarping
   :alt: The Dewarping tab with the distortion grid

The :icon:`custom/dewarp-grid` **Dewarping** tab shows the page before dewarping,
with a grid between a top and a bottom curve. Editing the grid switches the page
to **Manual**.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Action
     - Effect
   * - Drag an inner point
     - Bends the curve.
   * - Click a curve between points
     - Adds a point.
   * - :kbd:`D` over an inner point
     - Removes the point.
   * - Drag an end point
     - Turns and stretches the whole curve.
   * - :kbd:`Ctrl` or :kbd:`Shift` + drag an end point
     - Moves the whole curve up and down, or left and right.
