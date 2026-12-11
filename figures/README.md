# README figures

The report figure numbers refer to the final *AIN320 Research Report – Clear* supplied in the README handoff. The five PNGs below are the project’s own diagrams and plots, copied byte-for-byte from the handoff. The report and presentation are reference material and are distributed separately.

| Asset | Source and scope |
|---|---|
| [Study design](study-design.svg) | New project schematic of the frozen data, the three training arms and the two evaluation designs. |
| [Backbone connectivity](connectivity.svg) | New schematic of channel concatenation and residual addition, drawn from the architecture descriptions and the model builders. |
| [Figure 4](report_04_adapted_classification_pipeline.png) | Final report’s adapted three-class and binary classification pipeline. |
| [Figure 5](report_05_validation_macro_f1.png) | Final report’s three-epoch TBX11K validation curves. |
| [Figure 6](report_06_matched_external_performance.png) | Final report’s epoch comparison on the reserved Shenzhen and Montgomery subsets. |
| [Figure 7](report_07_ecdf_score_distributions.png) | Final report’s pooled DenseNet-121 score distributions at epoch 3. |
| [Figure 9](report_09_threshold_sensitivity.png) | Final report’s validation-only precision–recall gap comparison. |
| [Offline playback](offline-demo.png) | Actual screenshot of the distributed offline HTML page displaying saved values. This version has no radiograph pixels. |
| [Live comparison](live-comparison.png) | Actual results panel from a local CPU inference request on the held-out Montgomery case MCUCXR_0022_0. The image panel and thumbnails are outside the crop. The cohort table uses saved metrics. |

No public reuse clearance was established for the IEEE illustrations in report Figures 2 and 3. The main README links to Huang et al., original Figure 1, and He et al., original Figure 2. The new connectivity schematic uses no artwork from either paper. [IEEE permissions guidance](https://journals.ieeeauthorcenter.ieee.org/choose-a-publishing-agreement/avoid-infringement-upon-ieee-copyright/).

Report Figures 1 and 8 contain radiographs from multiple sources. Public redistribution rights for the combined panels remain unconfirmed. Obtain the images directly from the providers listed in the [data guide](../data/README.md). The README uses the recorded scores to discuss those cases. These figure notes do not grant permissions for the source datasets, checkpoint packages or third-party publications.
