4. Select Content
#################

.. screenshot:: stage4_select_content
   :alt: Select Content with its Page Box and Content Box panels

Finds the area of the page that holds text and pictures, and the area of the
paper.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Box
     - What it is
   * - Content Box
     - The area around the text and pictures. Margins measures from it.
   * - Page Box
     - The paper. ScanTailor looks for content only inside it.

Each box has three modes. Dragging a side of a box in the view switches it to
**Manual**. **Apply to ...** copies the setting to other pages.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Mode
     - What it does
   * - **Disable**
     - The page box becomes the whole image. The content box becomes the page box.
   * - **Auto**
     - Finds the box by itself.
   * - **Manual**
     - Keeps the box you drew. When you change the split or the angle, the box
       follows the content, and changing back gives the box you drew.

**Auto** keeps most page numbers in the content box. A blank page gets no content
box, and Margins centres it. Check blank pages and pages that hold only a number.

Editing the content box
=======================

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Action
     - Effect
   * - Double click outside the box
     - Grows the box to take in the content under the pointer.
   * - Double click inside the box
     - Moves the nearest side to the content.
   * - :kbd:`Ctrl` or :kbd:`Shift` + double click
     - Moves only the top or bottom, or only the left or right side.
   * - :kbd:`Shift` + drag
     - Moves the whole box.
   * - **Create Content Box** (:kbd:`Ins`)
     - Adds a box on a page that has none.
   * - **Remove Content Box** (:kbd:`Delete`)
     - Removes the box. Both are in the view's right-click menu.

When to use the page box
========================

.. screenshot:: stage4_select_content_page_box_auto
   :alt: Select Content with the Page Box on Auto around the paper of a scan

Turn the page box to **Auto** when the scan shows a dark background, a scanner bed
or a shadow around the paper. Otherwise those edges can be taken for content.

* Tick **Fine Tune Page Corners** when the paper lies crooked and the corners of
  the box still show background.
* On a light background, such as a closed scanner lid, use **Manual** if **Auto**
  misses the paper edge.
* In **Manual**, **Width** and **Height** resize the box from its top left corner.
