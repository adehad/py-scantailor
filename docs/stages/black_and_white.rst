Black and white
###############

These panels of the :doc:`output` stage decide which pixels become black, and
which specks to remove. They show in **Black and White** and **Mixed** mode.

Binarization
============

.. screenshot:: stage6_output_edge_methods
   :alt: The Binarization panel with the EdgePlus method, its window size and coefficient

**Method:** chooses how the threshold between black and white is found.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Method
     - When to use it
   * - Otsu
     - Even lighting and clean paper. One threshold for the whole page.
   * - Sauvola, Wolf, Bradley
     - Uneven lighting, shadows or grey paper. They decide area by area.
   * - Fox, Window, Grad
     - Variants of Wolf, worth trying on a sample page.
   * - EdgePlus, BlurDiv, EdgeDiv
     - Faint strokes, such as pencil or light print, that other methods drop.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Control
     - What it does
   * - **Threshold:**
     - Move right for a darker, bolder result. Move left to drop faint marks
       and noise.
   * - **Window size:**
     - The area in pixels each local method looks at. Hidden for Otsu.
   * - **Coefficient:**
     - How much contrast it takes to make a pixel black. Each method has its own.

Compare methods on a sample page before you run the batch.

Despeckle
=========

.. screenshot:: despeckle_cautious despeckle_aggressive
   :alt: The Despeckling tab with the removed specks in red at level
   :captions: Cautious | Aggressive

**Despeckle** removes small specks of dirt and noise far from the text.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Level
     - When to use it
   * - Off
     - Clean scans, or when every mark matters.
   * - Cautious
     - The default. Removes only tiny dots, and keeps i-dots and Arabic dots.
   * - Normal
     - Visible speckle that Cautious leaves.
   * - Aggressive
     - Heavy speckle. Can erase full stops, accents and thin lines.

Choose the lowest level that removes the specks you can see. The
:icon:`lucide/wand-sparkles` **Despeckling** tab shows what goes: the specks the
level removes are red.
