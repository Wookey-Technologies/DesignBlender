# Three sizes of a T-shirt

1. Add the **T-shirt** starter. Open the Pattern Editor's **Sizes** panel.
2. Click **Make Sizes from Percent**. Keep `S, M, L` and `95, 100, 105`, then
   confirm. M is the base, the pattern as drawn.
3. Click S or L to edit that size with the usual point and curve tools. Turn
   on **Show All Sizes** to compare the outlines. Check the seam differences
   in the panel; **Even Side B** resizes that side's piece to match side A.

For measured changes, select points, type **X Change** and **Y Change**, and
click **Set Selected Points**. **Each Size Step** counts positions away from M
in the ordered list: S gets the opposite change and L gets the positive change.
A size name carries no numeric meaning.

Click **Simulate** after switching to let the carried cloth settle. Use a body
that matches the chosen size. In **Export DXF Pattern** or **Export SVG Pattern**,
turn on **All Sizes** to export the set.

To reuse a point change, select that point and click **Copy Selected Point
Change**, then select the receiving points and click **Paste Change to Selected
Points**. A seam difference names both pieces; click it to select the seam.

If switching reports crossing cloth, select the pieces and click **Reset** in
**Placement** before switching again. Reset returns the pieces to their starting
places and builds fresh cloth. Adjust those places if they overlap.

To print a paper pattern, open **Paper Patterns > Print & Fabric Layout** and set
**Sizes** to **All Sizes Nested**. Each piece carries all three cutting lines;
follow M's name and style in the first-page key. Shared edges name all sizes
that use them. Sewing lines are omitted to keep the nested pattern clear.
**Symmetric Pieces on Fold** keeps all sizes on the same fold. Print at 100%
and measure the test square before cutting.

For cloth estimates, set Fabric Layout's **Sizes** to **All Sizes Separately**.
The panel shows what to buy for each size. PDF contains a page set per size;
SVG saves a separate file for each size. These choices leave the current size,
drape and recorded animation alone. The choices are hidden for one size.
