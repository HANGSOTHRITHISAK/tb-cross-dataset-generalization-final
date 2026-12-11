# Obtain the source images

Download TBX11K from the [authors' repository](https://github.com/yun-liu/Tuberculosis). Keep the original ZIP at data/raw/TBX11K.zip and extract the release so that data/raw/tbx11k/TBX11K/imgs exists. Repackaged versions may have different filenames or checksums.

The US National Library of Medicine hosts the [Shenzhen and Montgomery collections](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/index.html). The acquisition script preserves each source listing. Run from the project root:

```powershell
python -m scripts.acquire_nlm shenzhen --destination data/raw/shenzhen
python -m scripts.acquire_nlm montgomery --destination data/raw/montgomery
```

Both site directories should contain CXR_png. Use the frozen assignments in manifests/ and the adjudications in audit/. They identify the actual images and duplicate exclusions used for the study. Patient identity could not be verified across the collections.

The dated source review did not establish permission to redistribute the complete mixed collection, report artwork, or trained weights publicly. Obtain radiographs from the original providers. The offline page can display the saved scores without them.
