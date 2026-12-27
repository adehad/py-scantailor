The six stages
##############

Each stage has its own options under the stage list, and works on the result of
the stage before it. Select a page to see that stage's result for it.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Stage
     - What it decides
   * - :doc:`Fix Orientation <fix_orientation>`
     - The rotation of each page and an optional trim of the scanner's border.
   * - :doc:`Split Pages <split_pages>`
     - Whether a scan holds one page or two, and where the split line lies.
   * - :doc:`Deskew <deskew>`
     - The rotation that straightens the text, and an optional oblique correction.
   * - :doc:`Select Content <select_content>`
     - The content box around the text and pictures, and the page box.
   * - :doc:`Margins <margins>`
     - The white space around the content, and the size the pages are matched to.
   * - :doc:`Output <output>`
     - The output resolution and mode. Three more pages cover
       :doc:`black_and_white`, :doc:`zones` and :doc:`dewarping`.

Plugins after Output
********************

A plugin adds a step after Output. The **+** button beside **Plugins**, below the six
stages, adds one. A plugin reads the output files and never changes them.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Kind of plugin
     - What it adds
   * - :doc:`Finds words </ocr>`
     - The words on each page, which the exported PDF holds as invisible text.

See :doc:`/plugins` to add, test or write one.

Debug mode
**********

**Tools > Debug Mode** shows how a stage's detection reached its result. Split
Pages, Deskew, Select Content and Output then add a tab for each step, which makes
every render slower. A plugin can add tabs too. See :doc:`/plugins`.

.. toctree::
   :maxdepth: 1

   fix_orientation
   split_pages
   deskew
   select_content
   margins
   output
   black_and_white
   zones
   dewarping
