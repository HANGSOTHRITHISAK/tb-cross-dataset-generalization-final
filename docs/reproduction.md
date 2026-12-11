# Reproducing the study

Run commands from the project root in PowerShell using Python 3.12. Use separate folders for inspecting the historical evidence and producing new outputs. Several runners deliberately refuse to overwrite completed runs.

## Environment and inputs

Activate the environment created in the README. The historical stack is recorded in requirements-m1.txt. Select the compatible CPU or CUDA build of torch 2.13.0 and torchvision 0.28.0 for your platform before installing the pins. CPU supports the demo and regression fixtures. The research training runners expect CUDA, telemetry and the resource limits in the original configurations.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-m1.txt
python -m pip check
$env:PYTHONUTF8 = '1'
```

Use a separate plotting environment with NumPy and Matplotlib for figure generation. Adding packages to the historical training environment can change its recorded binding. requirements.txt lists the broader project stack. For training, cache the official ImageNet weights first (an internet connection is needed once):

```powershell
python -c "from src.models.densenet import build_densenet121; from src.models.resnet import build_resnet18; build_densenet121(allow_download=True); build_resnet18(allow_download=True)"
```

## Data preparation

Follow [the data guide](../data/README.md). The submission already includes the reviewed split. To inspect how it was made, use a separate working copy containing the original data, the release ZIP and the supplied manual adjudication records. The following steps write metadata:

```powershell
python -m scripts.audit_data shenzhen montgomery
python -m scripts.audit_tbx11k
python -m scripts.finalize_tbx11k_audit
python -m scripts.build_tbx11k_split
python -m src.training.comparative prepare
```

Compare regenerated assignments to the supplied manifests before training. The [frozen evidence description](phase2-evidence-hardening.md) and [overlap audit](tbx11k-overlap-audit.md) describe the exclusions and why patient independence remains uncertain.

## Training and evaluation entry points

The following are research commands for a properly prepared working copy. For a new experiment, keep new run outputs and their validation thresholds together. The original H controller runs one epoch per session. Start from a fresh output path:

```powershell
python -m src.training.baseline_session --config configs/m3b.yaml --output-dir results/new-H-01 --max-seconds 3600
```

For another epoch, pass the completed session's latest.pt with `--resume` and choose a fresh output directory. The session checks the successful receipt and source/environment binding. The detailed baseline runbook is at `docs/m3b-baseline.md` inside `historical-source.zip`. A and B use their own single-epoch configurations. Develop each cutoff before evaluation:

```powershell
foreach ($run in 'A','B') {
    python -m src.training.comparative train --run $run --execute-phase2
    if ($LASTEXITCODE) { break }
    python -m src.training.comparative develop --run $run --execute-phase2
    if ($LASTEXITCODE) { break }
}
```

The historical continuation procedure authenticated all three epoch-1 boundaries first (`python -m scripts.comparative_extension A 1`, then B and historical). It then ran epochs 2 and 3 for A, then B, then historical, for example `python -m scripts.comparative_extension A 2`. This driver pins the original receipts, runner and environment. It will reject newly trained checkpoints. New weights require their own provenance, validation-selected thresholds and separately frozen evaluation decision.

| Historical step | Entry point from the project root |
|---|---|
| H validation precision-recall sweep | `python -m results.ain320_validation_precision_recall` |
| H frozen full-cohort evaluation | `python -m results.ain320_frozen_evaluation` |
| Full-cohort readback and uncertainty | `python -m results.ain320_generalization_review` |
| Epoch-1 matched evaluation | `python -m src.training.comparative evaluate --run A --execute-phase2` (repeat for B), then `python -m src.training.comparative reference --execute-phase2` |
| Epoch-3 matched evaluation | `python -m results.ain320_epoch3_evaluation` |
| Matched metrics and score distributions | `python -m results.ain320_epoch3_review` |
| Validation-only alternative cutoffs | `python -m results.ain320_validation_threshold_sensitivity` |

For the sensitivity analysis, extract research-evidence.zip into a **new analysis copy**, leaving out results/AIN320_Validation_Threshold_Sensitivity.zip so the runner can create its output. Run the last table entry in the plotting environment. Full-cohort and epoch-3 review builders also expect fresh output paths; the epoch-3 builder checks Git diffs and requires a Git working tree.

## Historical bindings and verification

For historical hash checks, overlay historical-source.zip into a separate copy. It restores the original bytes of the research code, protocol and configurations. Keep the documented version for reading. Extract the evidence, six demo weights and, for continuation checks, continuation-state-local-review.zip at the same root. The latter supplies optimizer, RNG and boundary states that an inference export alone cannot restore. A historical migration allowed only the reviewed NVIDIA driver change from 621.01 to 621.47. The historical runner checks the runtime as well as the files when resuming.

For the regression fixtures run `python -m pytest -q tests`. With the evidence package and the four original preset images installed, also run `python -m pytest -q demo/test_demo.py`. With the six checkpoints, `python demo/test_demo.py --live` compares the live scores with archived scores. GPU fixture tests have their own opt-in conditions.

The epoch-1 H validation and frozen evaluation runners compare the *entire* src tree with their original binding. For those two runners, prepare a separate directory: copy configs/, data/ metadata, requirements files and demo-independent evidence there, then extract **historical-H-source.zip** into it. Start with no src/ directory. This gives the exact 28 source files in the hash-bound H receipt; the four later comparison modules would otherwise cause a rejection. The full historical-source.zip is for the later comparative experiment.
