# Does castration day 14 affect the androgen loop?

The loop became more prominent in 17 of 18 paired fits. With the archived two-step input and the largest samples, the median ring score rose from 0.209 to 0.342. The median stage order stayed at 98 of 120 triples. This sensitivity check gives no independent reason to exclude a biological stage. No matched controls or p-values were computed.

We used the [same 93 genes, expression layers and balanced samples](../single-log/README.md). We removed both castration day 14 (C14) libraries, kept regeneration day 14 (R14) and refitted three PCs, six local PCA half-steps, H₁ persistence and weighted cHunter coordinates without MAGIC. No cells were replaced. The neighbourhood remained at 10% of cells, so the neighbour count fell with sample size.

Each arrow compares three-draw medians with C14 included and omitted. A higher [ring score](../../../pilot150/TABLES.md#ring-score-and-decisions) indicates a loop that stands out more relative to other loops and the diameter of the entire cloud. Order counts how many of the 120 triples of mean stage angles occur in chronological circular order after choosing a single direction. We scored both fits on the **same ten remaining stages**, including for the original fit.

| Original → retained cells | Single log ring | Two-step ring | Single log order / 120 | Two-step order / 120 |
|---|---|---|---|---|
| 1,100 → 1,000 | 0.102 → 0.151 | 0.310 → 0.352 | 90 → 98 | 98 → 98 |
| 2,200 → 2,000 | 0.072 → 0.095 | 0.284 → 0.323 | 104 → 104 | 98 → 98 |
| 4,400 → 4,000 | 0.062 → 0.087 | 0.209 → 0.342 | 96 → 104 | 98 → 98 |

With single log, the diameter shrank in all nine fits. The score's numerator (longest lifetime minus the weighted remaining lifetimes) fell in six. One score increase at 2,000 cells was smaller than 0.00001. With two-step preprocessing the numerator grew in eight of nine fits, including all three largest samples. The sole fall in two-step ring score occurred in the third 1,100-cell sample, from 0.192 to 0.162. At 4,400 cells, the third sample's ten-stage order rose from 80 to 98 of 120 despite the unchanged median.

## Reuse

- [Design](DESIGN.md), [input hashes](inputs.json), [all fits](observed.csv) and [medians](medians.csv). The input codes are `single` for single log and `log` for the archived two-step layer. The draws overlap. This comparison was motivated by the prior diameter check.
- [Geometry](geometry.npz) contains 18 new fits keyed by `{input}_{original cell count}_{draw}_{field}`. Each preserves the retained row indices, stage and library codes, original selection mask, gene indices, PCs, smoothed points, diagram, cocycle, solution, support, phase in turns and representative loop. Original fits are in the [single-log](../single-log/geometry.npz) and [two-step](../all-stages/geometry.npz) archives.
- The [implementation](../../androgen_omit_c14.py) verifies sample membership, retained library counts, winding, diameters and scores. To reproduce the summaries from the saved fits, run these commands from the repository root. To refit the observed loops, omit the flag after preparing the two original expression matrices as described in the linked pilots.

```bash
source benchmarks/pilot150/env.sh
python -m benchmarks.enrichment.androgen_omit_c14 --readout-only
```
