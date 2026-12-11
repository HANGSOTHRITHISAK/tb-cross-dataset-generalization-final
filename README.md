# Cross-Dataset Generalization of Deep Learning for Tuberculosis Classification in Chest X-rays

HANG Sothrithisak and Jothimuni Vinod Avishka Mendis  
AIN 320 002 · Computer Vision · American University of Phnom Penh · Lecturer Rottana Ly

A DenseNet-121 trained on TBX11K reached **97.25% binary accuracy** on its internal test set. Applied unchanged to two other hospitals’ collections, it reached **66.77% on Shenzhen** and **66.67% on Montgomery**. We investigated what carried across hospitals: the network’s ability to rank images by TB score, the decision threshold, or both.

[Try the demo](#run-the-demonstration) · [Data and training](#data-and-training) · [Networks](#networks) · [Results](#results) · [Reproduction guide](docs/reproduction.md)

The primary experiment transferred one model and cutoff to the **full external datasets**. In the follow-up, three training configurations were compared on **identical reserved images**. The distinction matters because pooled training used other images from both external sites.

## Data and training

TBX11K distinguishes Healthy, Sick non-TB and TB. Shenzhen and Montgomery supply normal and TB-consistent labels. For binary evaluation, both internal negative classes count as non-TB. For pooled training, an external normal image served as a Healthy proxy.

| Dataset | Training images | Validation images | Held-out images |
|---|---:|---:|---:|
| TBX11K | 5,780 | 1,239 | 1,238 |
| Shenzhen, matched follow-up | 530 (pooled arm only) | — | 132 |
| Montgomery, matched follow-up | 110 (pooled arm only) | — | 28 |

Some TBX11K source material overlaps the external collections. After source filtering, the team identified 126 exact duplicate pairs by file hash and confirmed 17 transformed pairs by reviewing perceptual matches. Keeping one representative per duplicate family left 8,257 images for a class-stratified 70/15/15 split. No retained image exactly matched an external image. Patient identifiers were unavailable, so the checks establish image-level controls only. [Source downloads](data/README.md) · [Provenance](docs/phase2-evidence-hardening.md) · [Overlap audit](docs/tbx11k-overlap-audit.md)

| Arm | Model and training source | Updates per epoch |
|---|---|---:|
| H | DenseNet-121 on TBX11K | 2,890 |
| A | ResNet-18 on TBX11K | 2,890 |
| B | DenseNet-121 on TBX11K, Shenzhen and Montgomery | 3,210 |

The reserved Shenzhen subset comprised 65 normal and 67 TB-consistent images. Montgomery had 16 normal and 12 TB-consistent images. These small denominators matter when interpreting percentages.

All three arms used seed 42, FP32, batch size 2, unweighted cross-entropy and AdamW with learning rate and weight decay both 0.0001. Images were converted to RGB, resized to 224 × 224 and normalized using fixed ImageNet statistics. Only training images received small rotations and translations. On the 6 GiB RTX 2060 Max-Q, the three training epochs took 28.3 minutes for A, 107.2 for H and 125.6 for B, excluding validation.

## Networks

We used torchvision’s ImageNet-1K pretrained DenseNet-121 and ResNet-18. In a dense block, each layer reads earlier feature maps as separate input channels. In a residual block, the learned output and shortcut are added element by element. These choices change how information travels through the network while leaving the training task and evaluation rule the same.

| Component | DenseNet-121 (H and B) | ResNet-18 (A) |
|---|---|---|
| Stem | 7 × 7 convolution, stride 2; normalization, ReLU and max pooling | Same stem operations |
| Four stages | Dense blocks of 6, 12, 24 and 16 layers; growth rate 32. Transitions reduce channels and downsample. | Four stages of two basic blocks each, with 64, 128, 256 and 512 channels. A projection aligns the shortcut when dimensions change. |
| Global average pooling | 1,024 features per image | 512 features per image |
| Original head → study head | 1,024 → 1,000 replaced by 1,024 → 3 | 512 → 1,000 replaced by 512 → 3 |
| Fine-tuning | All layers updated | All layers updated |

<details>
<summary>Detailed architecture configuration (Table II of our report)</summary>

Both models receive 224 × 224 RGB images. The table shows the original backbone operations and the output size at each stage, followed by our replacement classifier.

| Stage | DenseNet-121 (H, B) | ResNet-18 (A) |
|---|---|---|
| Input | 224 × 224 × 3 | 224 × 224 × 3 |
| Stem convolution | 7 × 7, 64; stride 2 → 112 × 112 × 64 | 7 × 7, 64; stride 2 → 112 × 112 × 64 |
| Max pooling | 3 × 3; stride 2 → 56 × 56 × 64 | 3 × 3; stride 2 → 56 × 56 × 64 |
| Stage 1 | [1 × 1, 128; 3 × 3, 32] × 6 → 56 × 56 × 256 | [3 × 3, 64; 3 × 3, 64] × 2 → 56 × 56 × 64 |
| Transition 1 | 1 × 1, 128; 2 × 2 avg. pool, stride 2 → 28 × 28 × 128 | — |
| Stage 2 | [1 × 1, 128; 3 × 3, 32] × 12 → 28 × 28 × 512 | [3 × 3, 128; 3 × 3, 128] × 2 → 28 × 28 × 128 |
| Transition 2 | 1 × 1, 256; 2 × 2 avg. pool, stride 2 → 14 × 14 × 256 | — |
| Stage 3 | [1 × 1, 128; 3 × 3, 32] × 24 → 14 × 14 × 1,024 | [3 × 3, 256; 3 × 3, 256] × 2 → 14 × 14 × 256 |
| Transition 3 | 1 × 1, 512; 2 × 2 avg. pool, stride 2 → 7 × 7 × 512 | — |
| Stage 4 | [1 × 1, 128; 3 × 3, 32] × 16 → 7 × 7 × 1,024 | [3 × 3, 512; 3 × 3, 512] × 2 → 7 × 7 × 512 |
| Global average pooling | Final BN, ReLU and pooling → 1,024 features | Global average pooling → 512 features |
| Original classifier | Linear: 1,024 → 1,000 logits | Linear: 512 → 1,000 logits |
| **Adapted classifier** | **Linear: 1,024 → 3 logits** | **Linear: 512 → 3 logits** |

Output sizes are height × width × channels. Brackets indicate repeated dense layers or residual blocks, and convolution entries specify kernel size and output channels. Both stems use batch normalization (BN) and ReLU. DenseNet uses growth rate 32 and compression 0.5. ResNet downsamples in the first block of stages 2–4 using stride 2 in the first convolution and a 1 × 1 stride-2 shortcut projection with BN. All backbone weights were fine-tuned.

</details>

The original papers illustrate a dense block in Huang et al., Figure 1, and a residual block in He et al., Figure 2. [DenseNet, CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Huang_Densely_Connected_Convolutional_CVPR_2017_paper.html) · [ResNet, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)

![Two pretrained backbones feed replacement three-output heads, followed by a three-class or binary decision](figures/report_04_adapted_classification_pipeline.png)

*Report Figure 4. One backbone runs per model. The same three logits support two different decisions.*

The largest logit determines the three-class prediction. For binary evaluation, we apply softmax and call TB when the TB score reaches the cutoff. For each model and evaluated epoch, we chose the cutoff on **TBX11K validation only**: maximize recall at precision of at least 80%, then prefer fewer false positives and, if still tied, the higher cutoff. The cutoff travels unchanged to every test cohort. [Six exact cutoffs and checkpoint identities](docs/checkpoints.md)

## Results

### Original transfer to the full cohorts

H at epoch 1 used a TB cutoff of 0.7813. The number of false positives rose from 26 internally to 145 on Shenzhen, even though the Shenzhen cohort was smaller.

| Cohort | Images | Binary accuracy | Sensitivity | Specificity | AUROC |
|---|---:|---:|---:|---:|---:|
| TBX11K internal | 1,238 | 97.25% | 93.33% | 97.67% | 0.9890 |
| Full Shenzhen | 662 | 66.77% | 77.68% | 55.52% | 0.7610 |
| Full Montgomery | 138 | 66.67% | 62.07% | 70.00% | 0.7582 |

### Following training to epoch 3

We resumed each arm from its first-epoch boundary. Checkpoint selection preferred higher **three-class validation macro-F1**, then lower loss, then the earlier epoch. Macro-F1 gives each class equal weight. All three arms selected epoch 3, although A dipped at epoch 2.

![Validation macro-F1 by epoch for H, A and B; A dips at epoch 2 and finishes highest](figures/report_05_validation_macro_f1.png)

*Report Figure 5. These are development scores. On the separate internal test set, A reached 98.06% three-class accuracy and 96.58% macro-F1 at epoch 3.*

### Matched external comparison

Each row below uses the same 132 Shenzhen and 28 Montgomery images. Compare H with A to change the backbone while retaining the training data. Compare H with B to examine pooling, which changes both the training distribution and the number of updates.

| Arm | Epoch | Shenzhen accuracy | Shenzhen F1 | Shenzhen AUROC | Montgomery accuracy | Montgomery AUROC |
|---|---:|---:|---:|---:|---:|---:|
| H | 1 | 66.67% | 70.27% | 0.7881 | 67.86% | 0.6823 |
| H | 3 | 71.97% | 77.30% | 0.8664 | 60.71% | 0.6615 |
| A | 1 | 59.85% | 53.10% | 0.6661 | 46.43% | 0.6146 |
| A | 3 | 53.03% | 68.37% | 0.8025 | 46.43% | 0.4583 |
| B | 1 | 89.39% | 89.86% | 0.9325 | 42.86% | 0.6979 |
| B | 3 | 71.97% | 77.30% | 0.9109 | 42.86% | 0.7656 |

![Paired bars compare epoch 1 and epoch 3 external accuracy and AUROC by model and site](figures/report_06_matched_external_performance.png)

*Report Figure 6. B had the strongest matched Shenzhen result at epoch 1. On Montgomery, H at epoch 1 achieved the highest accuracy.*

### Why Montgomery’s AUROC and accuracy diverged

At epoch 3, B reached **0.7656 AUROC** on Montgomery. AUROC measures how often a positive ranks above a negative across possible cutoffs. At the actual cutoff of **0.1535**, *every* Montgomery image was called TB: 12 true positives and 16 false positives. That gives 100% sensitivity, **zero specificity**, and 42.86% accuracy. Better ranking can coexist with an unusable cutoff for that cohort.

![Empirical cumulative TB-score distributions for B at epoch 3; all Montgomery scores lie above the cutoff](figures/report_07_ecdf_score_distributions.png)

*Report Figure 7. Read each curve as the fraction of a class at or below a given score. At the dashed cutoff, both Montgomery curves are still at zero.*

One normal Montgomery example scored 0.9066 and became a false positive. A TB-consistent Shenzhen example scored 0.1183 and became a false negative under the same rule. The demo lets readers inspect the saved decisions. [Matched confusion counts](results/tables/binary-metrics.csv) · [Three-class test metrics](results/tables/three-class-metrics.csv) · [Score distributions](results/tables/score-distributions.csv)

### How sensitive was the validation cutoff?

On the same validation scores we compared four rules: the study’s precision-constrained rule, maximum F1, maximum balanced accuracy and a fixed 0.5 cutoff. Maximum F1 narrowed the absolute gap between precision and recall in five of six model/epoch comparisons. In the sixth it selected the same cutoff. For H at epoch 3, the gap fell from 13.10 to 0.77 percentage points. These alternatives were evaluated only on validation data; their external performance is unknown.

![Validation precision–recall gaps for the study rule and maximum F1 at both evaluated epochs](figures/report_09_threshold_sensitivity.png)

*Report Figure 9. Shorter bars mean precision and recall are closer. A smaller gap alone does not establish higher accuracy or better transfer.*

## Run the demonstration

Open [demo/Offline.html](demo/Offline.html) locally for four recorded cases, all six model/epoch combinations and comparison mode. The distributed page contains the scores and reference labels. To display the original radiographs, obtain the four source images and rebuild the page locally.

For server playback, extract **research-evidence.zip** into the project root. For live inference also extract **checkpoints-local-review.zip** there. PNG and JPEG uploads can run without the training datasets. Original held-out previews and live preset inference need the corresponding source files. The [checkpoint inventory](docs/checkpoints.md) gives the exact paths, sizes, hashes and thresholds.

From the root in PowerShell, set up Python 3.12 and launch recorded mode:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install Pillow
.\.venv\Scripts\python.exe demo/app.py --browser
```

For live mode, install the matching PyTorch and torchvision pair in that environment as described in the [reproduction guide](docs/reproduction.md). Windows users can then launch demo/Start.cmd. [Demo controls and image setup](demo/README.md).

**Package availability.** Public hosting links are pending. Package filenames below identify the local review copies. Redistribution of trained weights remains subject to review.

![Offline demo showing a held-out case, recorded probabilities and its validation cutoff without image pixels](figures/offline-demo.png)

*Offline playback. The case and scores are saved. Source radiographs are obtained separately.*

![Live CPU comparison for one Montgomery negative showing that H, A and B all called it TB](figures/live-comparison.png)

*Live CPU inference on the same Montgomery image at epoch 3, cropped to the results panel. The upper table contains new predictions; the lower table shows saved results for the 28-image cohort.*

### Which files do I need?

| Task | Required inputs |
|---|---|
| Four recorded examples offline | Open demo/Offline.html directly. No packages or Python required. |
| Browse all saved predictions | Extract research-evidence.zip into the root and run the demo with Python and Pillow. |
| Run a new PNG or JPEG through a model | Also install PyTorch and torchvision and extract checkpoints-local-review.zip into the root. |
| Display or score an original held-out image | Obtain that source image at its manifest path. The demo checks its bytes. |
| Inspect published metrics or repeat the validation sensitivity analysis | Use the saved predictions and validation records in research-evidence.zip. The plotting command is in the reproduction guide. |
| Rerun historical held-out inference | Use the original datasets, evidence, weights and matching source overlay. The epoch-3 evaluator also authenticates the continuation states. A compatible historical runtime is required. |
| Train or resume | For new training, obtain the original datasets and ImageNet starting weights. The documented runners support fresh H sessions and the initial A/B epoch. For historical checks, use historical-H-source.zip for the original H evaluation or historical-source.zip for the comparison. The continuation driver requires the original receipts and runtime. Historical resumption also needs continuation-state-local-review.zip and the source overlay. |

Newly trained weights can produce different scores and need their own validation cutoffs and provenance. The demo verifies the six original checkpoints before loading them.

## Repository guide

| Location | Contents |
|---|---|
| data/ | [Source downloads and layout](data/README.md), audit evidence and frozen manifests |
| configs/ | Training settings, dataset and recovery policies |
| src/ | Data processing, networks, training and evaluation |
| scripts/ | Acquisition, duplicate screening, splitting and epoch continuation |
| results/ | Six historical analysis/evaluation entry points and final summary tables |
| demo/ | Local inference server and offline results viewer |
| figures/ | [Figure sources and reuse notes](figures/README.md) |
| tests/ | Data, leakage, training and checkpoint regression tests |
| docs/ | Protocol, provenance and [commands for reproducing the study](docs/reproduction.md) |

## Interpretation and credits

This retrospective course project has no clinical validation. External comparisons are exploratory. The reserved sets were seen at the first evaluation, B trained on other images from those sources, and image-level deduplication cannot establish patient independence. Three epochs and one seed limit architecture comparisons. Pooling also added almost five times as many Shenzhen as Montgomery images. Source mix, class proportions and update count changed together, so this comparison cannot isolate their effects. Future work could use patient-grouped splits with verified identifiers, additional sites, repeated seeds and prospective threshold validation.

We thank the TBX11K authors, the NLM and the contributing hospitals. Dataset references: [Liu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Liu_Rethinking_Computer-Aided_Tuberculosis_Diagnosis_CVPR_2020_paper.html) and [Jaeger et al., 2014](https://doi.org/10.3978/j.issn.2223-4292.2014.11.20). For the original images, see the [TBX11K authors’ release](https://github.com/yun-liu/Tuberculosis) and the [NLM Shenzhen and Montgomery collections](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html).