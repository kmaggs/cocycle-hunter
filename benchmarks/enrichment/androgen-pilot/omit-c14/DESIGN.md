# Leave out castration day 14

A post hoc sensitivity check prompted by the diameter endpoints in the [single-log pilot](../single-log/README.md). Use the 93-gene androgen panel with local PCA and no MAGIC. Remove both C14 libraries before fitting, keeping R14, without replacing cells. Keep the existing gene lists, expression transforms and three paired draws.

- For the primary comparison, the 1,100-cell reference becomes 1,000 cells. Refit both inputs and all 99 matched controls. Calculate the one-sided nominal tail from their three-draw median ring scores.
- For context, also refit the target on the larger 2,200 and 4,400 samples, leaving 2,000 and 4,000 cells. Keep these descriptive for a quick check.
- Refit the three PCs, six local PCA steps at 10% neighbours, persistence and the weighted coordinate from scratch. Compare order on the same ten retained stage means for the original and refitted coordinates.
- Do not reinterpret this as an independent test, drop cells from the main study or run a pathway screen.
