# Cross-Dataset Generalization of Deep Learning for Tuberculosis Classification in Chest X-rays

HANG Sothrithisak and Jothimuni Vinod Avishka Mendis  
AIN 320 002 · Computer Vision · American University of Phnom Penh · Lecturer Rottana Ly

How well does a TB decision threshold learned on one chest X-ray collection travel to another? We trained three image classifiers for **three epochs** and evaluated saved models at epochs 1 and 3. The primary transfer experiment used the full external cohorts. The follow-up compared models on the same reserved images.

| Arm | Network | Training images |
|---|---|---|
| H | DenseNet-121 | 5,780 TBX11K |
| A | ResNet-18 | Same 5,780 TBX11K |
| B | DenseNet-121 | TBX11K plus 530 Shenzhen and 110 Montgomery |

## Data and training

After source filtering, exact-hash screening and review of perceptual matches, one image per TBX11K duplicate family entered a seeded, class-stratified 70/15/15 split. The 8,257 retained images comprise 5,780 training, 1,239 validation and 1,238 internal test images. In the comparison, source- and label-stratified assignments reserved 132 Shenzhen and 28 Montgomery images for all three arms. B used the remaining external images for training. External normal images served as Healthy proxies.

DenseNet-121 reuses feature maps through dense connections. ResNet-18 uses residual connections. Both start with ImageNet weights and replace the last classification layer with three outputs for Healthy, Sick non-TB and TB. We used RGB images resized to 224 × 224, fixed ImageNet normalization and small training-only rotations and translations. Seed 42, FP32, batch size 2, unweighted cross-entropy and AdamW with learning rate and weight decay both 0.0001 were common to the arms. Checkpoint selection preferred higher validation macro-F1, then lower loss, then the earlier epoch.

## Evaluation and findings

The largest of the three scores determines the internal class. For the binary evaluation, TB is positive when its softmax score reaches the model-specific cutoff. On TBX11K validation we maximized recall at precision of at least 80%, breaking ties by fewer false positives and then a higher cutoff. Each cutoff stayed fixed on the test cohorts.

H at epoch 1 achieved **97.25% binary accuracy** internally, **66.77%** on the full Shenzhen cohort and **66.67%** on full Montgomery. On matched Shenzhen images, first-epoch accuracy was **66.67% for H** and **89.39% for B**. By epoch 3 both reached **71.97%**. B classified every reserved Montgomery image as TB at both epochs, giving zero specificity. Internal three-class macro-F1 improved in all three arms. Ranking, binary decisions and three-class performance answer different questions. See the [matched binary results](results/tables/binary-metrics.csv) and [three-class results](results/tables/three-class-metrics.csv).

## Run the demonstration

Open **demo/Offline.html** for four recorded cases, all six model/epoch combinations and comparison mode. The distributed page contains the scores and reference labels. To display the original radiographs, obtain the four source images and rebuild the page locally.

For server playback, extract **research-evidence.zip** into the project root. For live inference also extract **checkpoints-local-review.zip** there. PNG and JPEG uploads can run without the training datasets. Original held-out previews and live preset inference need the corresponding source files. The [checkpoint inventory](docs/checkpoints.md) gives the exact paths, sizes, hashes and thresholds.

From the root in PowerShell, set up Python 3.12 and launch recorded mode:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install Pillow
.\.venv\Scripts\python.exe demo/app.py --browser
```

For live mode, install the matching PyTorch and torchvision pair in that environment as described in the [reproduction guide](docs/reproduction.md). Windows users can then launch demo/Start.cmd. [Demo controls and image setup](demo/README.md).

**Download links pending hosting approval:** research evidence, trained checkpoints, historical source and continuation state. Local review packages use those names. Public redistribution of trained weights remains subject to review.

### Which files do I need?

| Task | Required inputs |
|---|---|
| Four recorded examples offline | Open demo/Offline.html directly. No packages or Python required. |
| Browse all saved predictions | Extract research-evidence.zip into the root and run the demo with Python and Pillow. |
| Run a new PNG or JPEG through a model | Also install PyTorch and torchvision and extract checkpoints-local-review.zip into the root. |
| Display or score an original held-out image | Obtain that source image at its manifest path. The demo checks its bytes. |
| Inspect published metrics or repeat the validation sensitivity analysis | Use the saved predictions and validation records in research-evidence.zip. The plotting command is in the reproduction guide. |
| Rerun historical held-out inference | Use the original datasets, evidence, weights and matching source overlay. The epoch-3 evaluator also authenticates the continuation states. A compatible historical runtime is required. |
| Train or resume | For new training, obtain the original datasets and ImageNet starting weights. The documented runners support fresh H sessions and the initial A/B epoch. The three-arm continuation driver specifically requires the original receipts and runtime. Historical resumption also needs continuation-state-local-review.zip and the source overlay. |

Newly trained weights can produce different scores. They need their own validation cutoffs and provenance. The demo accepts the six authenticated original checkpoints. All package hosting links are pending; the review copies are available locally.

## Repository guide

| Location | Contents |
|---|---|
| data/ | [Source downloads and layout](data/README.md), audit evidence and frozen manifests |
| configs/ | Training settings, dataset and recovery policies |
| src/ | Data processing, networks, training and evaluation |
| scripts/ | Acquisition, duplicate screening, splitting and epoch continuation |
| results/ | Six historical analysis/evaluation entry points and final summary tables |
| demo/ | Local inference server and offline results viewer |
| tests/ | Data, leakage, training and checkpoint regression tests |
| docs/ | Protocol, provenance and [commands for reproducing the study](docs/reproduction.md) |

## Interpretation and credits

This retrospective course project has no clinical validation. External comparisons are exploratory. The reserved sets were seen at the first evaluation, B trained on other images from those sources, and image-level deduplication cannot establish patient independence. Three epochs and one seed limit architecture comparisons. Future work could use patient-grouped splits with verified identifiers, additional sites, repeated seeds and prospective threshold validation.

We thank the TBX11K authors, the NLM and the contributing hospitals. Dataset references are Liu et al., *Rethinking Computer-Aided Tuberculosis Diagnosis* (CVPR 2020), and Jaeger et al., *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases* (2014). Network references are Huang et al., *Densely Connected Convolutional Networks* (CVPR 2017), and He et al., *Deep Residual Learning for Image Recognition* (CVPR 2016).
