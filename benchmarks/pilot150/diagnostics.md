# Additional checks for phase reconstruction

Added after inspecting the 19 internal comparisons, the original 600-cell table and some early independent runs. These are explanatory comparisons on the same 20 independent 3,000-cell evaluation draws. They do not alter any detection rule, permutation, primary setting or choice of seed.

Compare cHunter on adjusted PC scores alone, ordinary local means at 150 neighbours for three half steps and the first three coordinates of the fitted diffusion geometry. For three-mode cHunter, use the first three modes of the same 24-coordinate diffusion fit, rescaled as a group to preserve the root mean square radius used by the phase solver. Retain the original solver, longest interval and all cells. Contrast the full 24-mode method with these checks on both isolated and mixed panels.

One reason a direct PC1–2 or D1–2 angle can fail is that the gradient occupies one of the first two axes. Report each of the three bivariate projections among axes 1, 2 and 3, plus a simple additional rule that chooses the pair with lowest standard deviation of radius divided by mean radius, before seeing labels. For each axis pair take the angle about its existing origin, without fitting another center. Include the projected-angle references on the same adjusted local and diffusion clouds. Keep these checks separate from the prespecified comparisons.
