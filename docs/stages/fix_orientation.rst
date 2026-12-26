1. Fix Orientation
##################

.. screenshot:: stage1_fix_orientation
   :alt: Fix Orientation with its Rotate panel

Turns pages that were scanned sideways or upside down, and cuts an optional
border from the scan.

Rotate
======

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Control
     - What it does
   * - :icon:`lucide/rotate-ccw-square` Rotate 90° counter-clockwise
     - For a page whose text points to the right. :kbd:`L` or :kbd:`Left` does
       the same.
   * - :icon:`lucide/rotate-cw-square` Rotate 90° clockwise
     - For a page whose text points to the left. :kbd:`R`, :kbd:`Right` or a
       double click does the same.
   * - **Reset**
     - Turns the page back to how it was scanned.
   * - **Apply to ...**
     - Copies the rotation and trim to other pages.

The arrow in the corner of the view shows the turn applied, in degrees.

Crop scan (trim)
================

.. screenshot:: stage1_fix_orientation_trim
   :alt: Fix Orientation with a manual trim of the scanner bed's border

Tick **Enable manual trim** to cut pixels from each edge of the scan, such as the
scanner bed's border. The four boxes name the edges of the scan as it was scanned,
before any turn. **Reset trim** sets them to zero, and unticking the box removes
the trim.
