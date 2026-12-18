# 150-gene preprocessing pilot

## Internal check chosen on 18 December 2026

Draw 19001 is for development, including choices made after seeing scores and plots. I selected the first successful local PCA combination there before fitting any of the following methods on 19002–19020. These are new 3,000-cell fits on the nested 150-gene panel. Other panels from these same underlying simulations contributed to earlier analyses. This is an internal check, separate from the original comparison.

Use all 3,000 cells and the first 150 spliced genes in the saved random order. Apply one recipe to every cell, without selecting cells by angle or dropping observations. Use Ripser with coefficients modulo three. The longest H1 interval and its midpoint determine the cHunter coordinate exactly as in the comparison. Do not use labels to set orientation, choose the bar or fit the graph. Compare the following recipes.

- Reference is log-normalized counts and three ordinary PC scores.
- Local PCA alone repeats the following three times on the reference scores. Recompute the closest 150 other cells and use Gaussian weights with standard deviation set by neighbour 150. Estimate the first local PC and move halfway towards the local mean only along the plane perpendicular to that PC.
- Count adjustment alone uses three PCs of per-gene negative binomial residuals after a size factor based on mean log1p counts across the 150 genes. Match the cloud's root mean square radius to the reference before smoothing.
- The primary candidate combines the count adjustment and the same local PCA procedure.
- Check the contribution of the tangent restriction by using the same mean shifts without that restriction on adjusted scores.
- An alternative uses the adjusted PC graph, 100 binary neighbours, union symmetrisation, 24 nonconstant modes and eight diffusion steps. It is a truncated diffusion distance. Also show the direct angle of the first two original and adjusted PCs as orientation references. These angles do not test for a loop.

The main readout is the agreement of original fitted angles with simulated phase allowing rotation and reversal. Report rank agreement, angular coverage and the ratio of the two longest lifetimes to help interpret it. Report paired mean changes for the 19 draws. Show the development example, a typical follow-up draw chosen by closeness to the median candidate raw-angle agreement, and the weakest follow-up by that score. Report rather than discard failures.

Compare the reference and primary candidate on two negative controls per draw, an open trajectory of 3,000 cells with the 150 genes from the saved arc control, and the matched cycle counts with each column independently shuffled before normalization. Also check the diffusion alternative. Summarize the continuous ring score on each group. Separately contrast paired cycle and control scores. No clinical or biological threshold follows from this pilot. Positive and negative panels must undergo identical preprocessing. Any full graph with 300 genes is a separate extra-information diagnostic.

This file records the main choices before internal checking. Further exploration on 19001 can continue independently and must be labelled separately. No benchmark on biological samples is resumed here.
