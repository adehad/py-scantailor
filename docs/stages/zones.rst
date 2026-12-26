Pictures and zones
##################

On a **Mixed** page of the :doc:`output` stage, ScanTailor finds the pictures and
keeps them in colour. Zones correct what it finds, and fill zones paint areas
over.

Picture shape
=============

.. screenshot:: stage6_output_picture_shape
   :alt: The Picture Shape panel in mixed mode

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - What it does
   * - **Off**
     - Finds no pictures. Only the zones you draw count.
   * - **Free**
     - Follows the outline of each picture.
   * - **Rectangular**
     - Puts a picture zone around each picture. **Sensitivity (%):** trims the
       sides of the rectangle.
   * - **Higher search sensitivity**
     - Also finds faint pictures. Can take stains or large headings for pictures.

A detected zone you move, reshape or copy becomes yours, and later detection
leaves it alone.

Drawing a zone
==============

.. screenshot:: stage6_tab_picture_mask
   :alt: The Picture Zones tab in mixed mode with the picture mask shown

Open the :icon:`lucide/image` **Picture Zones** or :icon:`lucide/paint-bucket`
**Fill Zones** tab and click to start a zone. The Picture Zones tab also shows the
picture mask, pulsing slowly, so you can see the page under it.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Key
     - How to draw
   * - :icon:`custom/zone-polygon` :kbd:`Z` Polygon
     - Click the corners. Finish with a double click, :kbd:`Enter`, or a click
       on the first corner.
   * - :icon:`lucide/lasso` :kbd:`X` Freehand
     - Drag an outline.
   * - :icon:`lucide/square-dashed` :kbd:`C` Rectangle
     - Drag a rectangle.

The key you press becomes the default. **Tools > Settings** sets it too.

Changing a zone
===============

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Action
     - Effect
   * - Drag a corner
     - Moves it. :kbd:`Ctrl` squares the corner.
   * - Press on an edge
     - Adds a corner there.
   * - Hover over a corner and press :kbd:`D`
     - Removes the corner.
   * - :kbd:`Shift` + drag inside
     - Moves the zone. :kbd:`Shift+Ctrl` moves a copy.
   * - :kbd:`Ctrl+Alt` + click
     - Copies the latest zone there.
   * - :kbd:`Delete` over the zone
     - Removes it.

The status bar says what a click or drag does where the pointer is.

.. screenshot:: stage6_zone_menu
   :alt: The context menu of a picture zone

Right-click a zone for its menu. **Properties** of a picture zone sets its layer.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Layer
     - What it does
   * - Subtract from all layers
     - Removes the area from every picture.
   * - Add to auto layer
     - Adds the area to the pictures ScanTailor found.
   * - Subtract from auto layer
     - Removes the area from the pictures ScanTailor found.
   * - Add to foreground
     - Keeps the colour of the ink in the area.
   * - Add to background
     - Keeps the colour of the paper in the area, around the ink.

.. screenshot:: stage6_zone_properties
   :alt: The layer choices of a picture zone

Fill zones
==========

.. screenshot:: stage6_tab_fill_zones
   :alt: The Fill Zones tab with a fill zone drawn over the page

A fill zone paints its area in one colour, for example to clear a stain. **Pick
color** in its menu lets you click a colour on the page. :kbd:`Esc` cancels.
