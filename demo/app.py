"""Local AIN 320 demonstration. Recorded mode stays independent of PyTorch."""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import sys
import threading
import time
import webbrowser
import zipfile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "results/AIN320_Comparative_Epoch3_Heldout_Review.zip"
DIGEST = "0486afc52b2a62ac235de747582b5fbc88af749f9b1457a9d8cb9028d486447b"
PRESETS = [
    "tbx11k:health/h3464.png",
    "shenzhen:CHNCXR_0612_1",
    "montgomery:MCUCXR_0022_0",
    "shenzhen:CHNCXR_0391_1",
]
SITES = ["tbx11k", "shenzhen", "montgomery"]
LOCK = threading.Lock()


def checked(path, digest):
    if not path.is_file():
        hint = ("Extract research-evidence.zip into the repository root." if path == ARCHIVE else
                "Extract the checkpoint package into the repository root." if path.suffix == ".pt" else
                "Obtain the original dataset and follow data/README.md.")
        raise FileNotFoundError(f"Missing {path.name}. {hint}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Integrity check failed for {path.name}")
    return data


# Subtract the largest logit before exponentiating to keep the three probabilities numerically stable.
def softmax(logits):
    weights = [math.exp(x - max(logits)) for x in logits]
    return [x / sum(weights) for x in weights]


class Evidence:
    def __init__(self):
        self.samples = {}
        self.models = {}
        self.metrics = {}
        self.results = {}
        with zipfile.ZipFile(io.BytesIO(checked(ARCHIVE, DIGEST))) as z:

            def rows(name):
                return csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))

            for name in ("tbx11k_split", "exploratory_external_split"):
                for r in rows(f"data/manifests/{name}.csv"):
                    if r["split"] in ("internal_test", "exploratory_test"):
                        sid = r["sample_id"]
                        label = int(r.get("internal_label", r.get("training_class")))
                        self.samples[sid] = (label, r["checksum_sha256"])
                        self.results[sid] = {}
            for r in rows("tables/binary-metrics.csv"):
                key = r["model"].replace("historical", "H") + r["epoch"]
                self.metrics.setdefault(key, {})[r["cohort"].lower()] = {
                    k: float(r[k]) for k in ("accuracy", "specificity", "auroc", "n")
                }
            for run in ("historical", "A", "B"):
                for epoch in (1, 3):
                    key = run.replace("historical", "H") + str(epoch)
                    if epoch == 3:
                        directory = f"results/comparative-epoch3/{run}"
                        checkpoint = (
                            f"results/comparative-extension/{run}/epoch-03/best.pt"
                        )
                    elif run == "historical":
                        directory = "results/comparative/reference"
                        checkpoint = (
                            "results/m3b-io-recovery/epoch-01-boundary-final/best.pt"
                        )
                    else:
                        directory = f"results/comparative/{run}/evaluate"
                        checkpoint = f"results/comparative/{run}/train/best.pt"
                    if key == "H1":
                        config = (
                            z.read("configs/comparative.yaml")
                            .decode()
                            .split("historical_reference:")[1]
                        )
                        threshold = float(config.split("threshold:")[1].split()[0])
                        receipt = json.loads(
                            z.read(
                                "results/comparative-extension/historical/epoch-03/receipt.json"
                            )
                        )
                        digest = receipt["binding"]["extension"]["origin"][
                            "best_sha256"
                        ]
                    else:
                        receipt = json.loads(z.read(directory + "/receipt.json"))
                        threshold = receipt["threshold"]
                        digest = receipt["checkpoint_sha256"]
                    self.models[key] = (ROOT / checkpoint, digest, threshold)
                    for site in SITES:
                        for row in rows(f"{directory}/{site}_test.csv"):
                            sid = row["sample_id"]
                            if (
                                int(row["true_class"]) != self.samples[sid][0]
                                or key in self.results[sid]
                            ):
                                raise ValueError(f"Label or duplicate error for {sid}")
                            # Recover the displayed probabilities from the saved logits and check the archived TB call.
                            scores = softmax(
                                [
                                    float(row["logit_" + c])
                                    for c in ("healthy", "sick_non_tb", "tb")
                                ]
                            )
                            stored = float(row["tb_score"])
                            if abs(scores[2] - stored) > 1e-12 or (
                                stored >= threshold
                            ) != bool(int(row["predicted_tb"])):
                                raise ValueError(
                                    f"Inconsistent saved decision for {sid}"
                                )
                            scores[2] = stored
                            self.results[sid][key] = scores
        if len(self.samples) != 1398 or any(len(v) != 6 for v in self.results.values()):
            raise ValueError("Incomplete matched cohort")

    def catalog(self, offline=False):
        return {
            "presets": PRESETS,
            "samples": {
                sid: self.samples[sid][0]
                for sid in (PRESETS if offline else self.samples)
            },
            "metrics": self.metrics,
            "cuts": {k: v[2] for k, v in self.models.items()},
        }

    def image(self, sid):
        _, digest = self.samples[sid]
        site, name = sid.split(":", 1)
        raw = ROOT / "data/raw" / site
        path = (
            raw / "TBX11K/imgs" / name
            if site == "tbx11k"
            else raw / "CXR_png" / (name + ".png")
        )
        return checked(path, digest)


# Rebuild the matching architecture, verify the saved bytes and load all parameters before inference.
@lru_cache(maxsize=6)
def model_for(path, digest, device, resnet):
    import torch

    from src.models.densenet import build_densenet121
    from src.models.resnet import build_resnet18

    torch.set_num_threads(2)
    state = torch.load(
        io.BytesIO(checked(path, digest)), weights_only=True, map_location="cpu"
    )
    model = (build_resnet18 if resnet else build_densenet121)(pretrained=False)
    model.load_state_dict(state["model_state"], strict=True)
    return model.eval().to(device)


def live(db, sid, keys, device="cpu"):
    return infer_bytes(db, db.image(sid), keys, device)


class InvalidUpload(ValueError):
    pass


# Use the evaluation transform for both uploads and held-out images so their scores are comparable.
def infer_bytes(db, image_bytes, keys, device="cpu", *, upload=False):
    with LOCK:
        import torch

        from src.data.transforms import build_transform

        with torch.inference_mode():
            try:
                formats = ("PNG", "JPEG") if upload else None
                with Image.open(io.BytesIO(image_bytes), formats=formats) as im:
                    if upload and (
                        im.width * im.height > 20000000
                        or getattr(im, "n_frames", 1) != 1
                    ):
                        raise ValueError("Invalid image dimensions or frame count")
                    tensor = build_transform(training=False)(im).unsqueeze(0).to(device)
            except (
                ValueError,
                OSError,
                SyntaxError,
                Image.DecompressionBombError,
            ) as exc:
                if upload:
                    raise InvalidUpload from exc
                raise
            predictions = {}
            for key in keys:
                path, digest, _ = db.models[key]
                model = model_for(path, digest, device, key[0] == "A")
                if device == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                logits = model(tensor).cpu()
                ms = (time.perf_counter() - start) * 1000
                if logits.shape != (1, 3) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid logits")
                predictions[key] = {
                    "scores": logits.double().softmax(1)[0].tolist(),
                    "ms": ms,
                }
            return predictions


def export(db):
    data = db.catalog(True)
    data["results"] = {s: db.results[s] for s in PRESETS}
    data["images"] = {}
    for sid in PRESETS:
        with Image.open(io.BytesIO(db.image(sid))) as im:
            preview = im.convert("RGB")
            preview.thumbnail((1400, 1400))
            buf = io.BytesIO()
            preview.save(buf, "PNG")
            data["images"][sid] = (
                "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
            )
    read = lambda name: (HERE / name).read_text(encoding="utf-8-sig")
    html = read("index.html").replace(
        '<link rel="stylesheet" href="style.css">',
        "<style>" + read("style.css") + "</style>",
    )
    html = html.replace(
        '<script src="app.js"></script>',
        "<script>window.snapshot="
        + json.dumps(data)
        + ";\n"
        + read("app.js")
        + "</script>",
    )
    (HERE / "Offline.html").write_text(html, encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        url = urlsplit(self.path)
        key = parse_qs(url.query).get("model", [""])[0]
        if url.path != "/upload" or key not in db.models:
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024**2:
                self.send_error(413)
                return
            data = self.rfile.read(length)
            body = json.dumps(infer_bytes(db, data, [key], upload=True)).encode()
        except (InvalidUpload, ValueError):
            self.send_error(400)
            return
        except Exception as exc:  # noqa: BLE001 - report live failure without recorded substitution
            print(type(exc).__name__, flush=True)
            self.send_error(503)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        params = parse_qs(url.query)
        mime = "application/json"
        status = 200
        try:
            if url.path in ("/", "/app.js", "/style.css"):
                name = url.path[1:] or "index.html"
                mime = {
                    "index.html": "text/html",
                    "style.css": "text/css",
                    "app.js": "text/javascript",
                }[name]
                body = (HERE / name).read_bytes()
            elif url.path == "/catalog":
                body = json.dumps(db.catalog()).encode()
            else:
                sid = params["id"][0]
                if sid not in db.samples:
                    raise KeyError(sid)
                if url.path == "/image":
                    mime, body = "image/png", db.image(sid)
                elif url.path == "/recorded":
                    body = json.dumps(db.results[sid]).encode()
                elif url.path == "/live":
                    keys = params["models"][0].split(",")
                    if not 1 <= len(keys) <= 3 or any(k not in db.models for k in keys):
                        raise KeyError("Invalid selection")
                    body = json.dumps(live(db, sid, keys)).encode()
                else:
                    raise KeyError(url.path)
        except KeyError:
            status, body = 404, b'{"error":"Unknown selection"}'
        except Exception as exc:  # noqa: BLE001 - isolate backend failures from recorded playback
            print(type(exc).__name__, str(exc), flush=True)
            status, body = 503, b'{"error":"Source or inference unavailable"}'
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Cache-Control",
            "private, max-age=600" if mime == "image/png" else "no-store",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass


def preload():
    try:
        import torch

        with LOCK:
            torch.set_num_threads(2)
            path, digest, _ = db.models["B3"]
            model_for(path, digest, "cpu", False)
        print("Live model ready", flush=True)
    except Exception as exc:  # noqa: BLE001 - isolate backend failures from recorded playback
        print("Live preload unavailable:", exc, flush=True)


if __name__ == "__main__":
    started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    try:
        db = Evidence()
        if args.export:
            export(db)
            sys.exit(0)
        server = ThreadingHTTPServer(("127.0.0.1", 8320), Handler)
    except Exception as exc:  # noqa: BLE001 - isolate backend failures from recorded playback
        print("Startup failed:", exc)
        if args.browser:
            webbrowser.open((HERE / "Offline.html").as_uri())
        sys.exit(1)
    url = "http://127.0.0.1:8320/"
    print(url, "ready in", round(time.perf_counter() - started, 2), "s", flush=True)
    threading.Thread(target=preload, daemon=True).start()
    if args.browser:
        webbrowser.open(url)
    server.serve_forever()
