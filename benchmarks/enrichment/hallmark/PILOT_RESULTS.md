# Choosing the PC count and density filter

**Decision.** Keep three PCs and all sampled cells. Two PCs were competitive. None of the four filters met the [selection rule](PILOT_PLAN.md). The [choice record](pilot/choice.json) and the 16 development draws were committed before the eight check draws or the 50-way rankings were scored. The original [plain text plan](pilot/plan-as-run.txt) matches the recorded hash. The Markdown copy corrects a relative link.

## Which controls separated?

The [simulator](../../simulate.py) produced 600 cells per draw. The isolated cycle, shuffled counts and open arc used 150 genes. The mixed panel used 150 cycle and 150 gradient genes. Its negative combined a gradient and 150 shuffled genes. Each panel used one log of 10,000 times the spliced fraction, with one added before the log. The simulated denominator comes from the panel because there is no whole-transcriptome background. The prostate denominator includes all genes.

**AUC** is the fraction of all positive–control draw pairs in which the positive has the larger ring score, with half credit for ties. A value of 0.5 is chance separation. The minimum AUC is the weakest of the three comparisons below. For a given simulation, **phase recovery** is circular rank agreement with true phase, allowing a common rotation and orientation, multiplied by the fraction of original cells with a supported coordinate. The weakest recovery is the smaller of the two positive panels' median recoveries. Both measures run from 0 to 1. The small numbers of simulations make the estimates noisy.

| PCs, no trimming | Development minimum AUC | Development weakest recovery | Check cycle vs shuffle | Check cycle vs arc | Check mixed vs gradient + shuffle | Check weakest recovery |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 0.477 | 0.391 | 0.500 | 0.250 | 0.266 | 0.449 |
| **3** | **0.465** | **0.366** | **0.656** | **0.750** | **0.516** | **0.475** |
| 5 | 0.453 | 0.284 | 0.516 | 0.500 | 0.531 | 0.372 |

The rule allowed 0.03 differences in minimum AUC and then 0.03 in weakest recovery. Two and three PCs qualified and the predeclared tie-break favoured the existing three-PC setting. The check results were examined after the decision. Mixed separation was close to chance. The comparison does not establish a reliable detector for mixtures. The [separate negative-binomial pilot](../../pilot150/RESULTS.md) used a different input and null test.

![Untrimmed point clouds at three choices of PC count](figures/dimensions.png)

## What did trimming remove?

Measure sparsity by distance to the 15th other point. Remove up to 2% or 5% with the greatest distances, before or after smoothing. Keep ties at the boundary. The algorithm has no centre or radius criterion. Each true-ring stress test added 18 labelled interior points among 600. Each disk had a filled centre and no true hole. The **90th percentile** is the upper tail of control scores, with 90% of values at or below it up to interpolation. The percentages below use the known interior labels only.

| Three PCs, 16 development draws | Interior points removed | Ring with noise, median | Disk, 90th percentile | Arc, 90th percentile | Minimum AUC |
|---|---:|---:|---:|---:|---:|
| Keep all | 0% | 0.493 | 0.207 | 0.158 | 0.465 |
| Before, 2% | 67% | 0.928 | 0.201 | 0.150 | 0.430 |
| Before, 5% | 100% | 0.927 | 0.203 | 0.159 | 0.480 |
| After, 2% | 67% | 0.670 | 0.280 | 0.225 | 0.508 |
| After, 5% | 92% | 0.883 | 0.308 | 0.241 | 0.465 |

Early filtering removed genuine interior noise in the geometric stress test. It did not increase the weakest simulated-expression AUC by the required 0.03. Trimming 2% after smoothing cleared that hurdle, but raised the upper tail of disk and arc controls by 0.074 and 0.066, above the permitted 0.02. In the eight held-out draws, the median filled-disk score rose from 0.106 to 0.197 after 2% trimming and to 0.230 after 5%. The accompanying figure uses the first held-out examples.

![Which points are removed](figures/trimming.png)

## Transfer to familiar biological panels

The same single-log transform and 1,100-cell draws were used throughout. The 48- and 71-gene panels are the previously defined VeloCycle subsets. They are distinct from the Hallmark HVG panels in the screen. Scores are medians over the first three draws, with no assessment of statistical significance.

| Setting | Androgen Response, 93 genes | Early cell cycle, 48 genes | Early cell cycle, 71 genes |
|---|---:|---:|---:|
| 2 PCs, keep all | 0.117 | 0.117 | 0.119 |
| 3 PCs, keep all | 0.102 | 0.074 | 0.083 |
| 5 PCs, keep all | 0.112 | 0.074 | 0.082 |
| 3 PCs, trim 2% before | 0.124 | 0.089 | 0.104 |
| 3 PCs, trim 5% before | 0.141 | 0.079 | 0.083 |
| 3 PCs, trim 2% after | 0.203 | 0.058 | 0.074 |
| 3 PCs, trim 5% after | 0.234 | 0.012 | 0.057 |

The apparent androgen gain comes from two changes. With 2% trimming after smoothing, the median lifetime contrast rose from 0.571 to 1.019 and the median diameter fell from 6.449 to 5.906. The median number of central cells removed was only four out of 22 total removals. Here central means less than half the median distance to the untrimmed smoothed mean. Both early panels lost contrast.

The simulation phase solver failed one development and two check winding checks, all with 5% trimming after smoothing. They received zero recovery and kept their geometric scores. There were no such failures for the chosen synthetic setting.

[All development draws](pilot/develop.csv) · [All held-out draws](pilot/check.csv) · [All transfer draws](pilot/transfer.csv) · [Settings and decision](pilot/choice.json) · [Back to the screening results](README.md)
