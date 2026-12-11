# Using the demonstration

Open Offline.html for portable playback. Select a case, epoch and model, or select Compare all models. This file shows saved outcomes for four held-out examples. Its image area explains when pixels are unavailable.

For the local server, extract the evidence archive into the repository root. Run `python demo/app.py --browser` in the configured environment. Recorded mode checks the evidence ZIP, then loads all 1,398 cases. Live mode also requires the six original checkpoints. To score your own single-frame PNG or JPEG, select Upload image or drop it on the image panel. The server processes uploads in memory (16 MiB and 20 megapixels maximum). They have no ground-truth label. The cohort table always uses recorded metrics. If live inference fails for a preset, the interface labels the fallback as recorded.

For local previews and an illustrated offline copy, obtain these exact originals using [the data guide](../data/README.md):

```text
data/raw/tbx11k/TBX11K/imgs/health/h3464.png
data/raw/shenzhen/CXR_png/CHNCXR_0612_1.png
data/raw/montgomery/CXR_png/MCUCXR_0022_0.png
data/raw/shenzhen/CXR_png/CHNCXR_0391_1.png
```

With the evidence package installed, run `python demo/app.py --export` in a local presentation copy. This regenerates Offline.html with verified image previews. Keep that illustrated copy local. The server binds to 127.0.0.1:8320. Stop it with Ctrl+C.
