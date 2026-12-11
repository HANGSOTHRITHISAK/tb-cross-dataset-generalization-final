"use strict";
const el = id => document.getElementById(id);
const sites = {tbx11k:"TBX11K", shenzhen:"Shenzhen", montgomery:"Montgomery"};
const classes = ["Healthy", "Sick non-TB", "TB"];
const names = {H:"H · DenseNet-121", A:"A · ResNet-18", B:"B · Pooled DenseNet-121"};
// The offline page supplies the same recorded scores as the server.
const offline = window.snapshot;
let catalog, sid, epoch = "3", mode = "recorded", comparing = false, request = 0;
let lastSelection = null;
let uploaded = null, preview = null;
const pct = x => (100*x).toFixed(2)+"%";
const fmt = x => x.toFixed(4);
const imageURL = id => offline ? offline.images[id] : "/image?id=" + encodeURIComponent(id);
const binary = positive => positive ? "TB" : "Non-TB";

// Only the local server can run a new prediction on image bytes.
async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Unavailable");
  return response.json();
}

function showMode() {
  for (const id of ["recorded","live"]) el(id).setAttribute("aria-pressed", mode === id);
  for (const button of el("epochs").children) button.setAttribute("aria-pressed",epoch === button.dataset.ep);
  el("compare").setAttribute("aria-pressed",comparing);
  el("compare").textContent = comparing ? "Single model" : "Compare all models";
  el("model").disabled = comparing;
  el("modelLabel").hidden = comparing;
  el("comparisonTitle").hidden = !comparing;
  el("epochs").parentElement.style.marginLeft = comparing ? "auto" : "";
}

function selectSample(id) {
  if (uploaded) mode = "recorded";
  uploaded = null;
  if (preview) URL.revokeObjectURL(preview);
  preview = null;
  el("uploadHint").textContent = offline ? "Uploads require the live backend" : "or drop PNG / JPEG here · live backend · 16 MiB max";
  el("recorded").disabled = el("compare").disabled = false;
  sid = id;
  const site = sid.split(":")[0];
  el("site").value = site;
  const sample = el("sample");
  if (sample.dataset.site !== site) {
    sample.dataset.site = site;
    sample.replaceChildren(...Object.keys(catalog.samples).filter(i => i.startsWith(site+":")).map(i => new Option(i.split(":")[1], i)));
  }
  sample.value = id;
  const ref = catalog.samples[id];
  el("reference").textContent = site === "tbx11k" ? classes[ref] : ref === 2 ? "TB-consistent" : "Normal (Healthy proxy)";
  el("scan").hidden = true;
  el("missing").hidden = true;
  el("scan").src = imageURL(id);
  el("scan").alt = sites[site] + " radiograph " + id;
  for (const button of el("presets").children) button.setAttribute("aria-pressed",button.dataset.id === id);
  render();
}

function details(key, scores) {
  const score = scores[2], cut = catalog.cuts[key], positive = score >= cut;
  const correct = positive === (catalog.samples[sid] === 2);
  const winner = scores.indexOf(Math.max(...scores));
  const label = (correct ? "True " : "False ") + (positive ? "positive" : "negative");
  const bars = scores.map((x,i) => `<div class="classRow ${i === winner ? "winner" : ""}">
    <span>${classes[i]}</span><div class="track"><span style="width:${100*x}%"></span></div><b title="${x}">${pct(x)}</b></div>`).join("");
  return `<div class="decision"><div><div class="eyebrow">Binary prediction</div><h2>${binary(positive)}</h2></div>
    ${uploaded ? "" : `<span class="outcome ${correct?"good":"bad"}">${correct?"✓":"×"} &nbsp;${label}</span>`}</div>
    <div class="barLabel"><span>TB score &nbsp;<b title="${score}">${pct(score)}</b></span>
    <span>Frozen threshold &nbsp;<b title="${cut}">${pct(cut)}</b></span></div>
    <div class="scale"><span style="width:${100*score}%"></span><i class="cut" style="left:${100*cut}%"></i></div>
    <div class="flex ends"><span>0%</span><span>100%</span></div>
    <p class="rule">The TB score is ${positive?"at or above":"below"} the validation threshold.</p>
    <div class="classes"><h3>Three-class softmax scores</h3>${bars}
    <div class="argmax">Argmax prediction <strong>${classes[winner]}</strong></div></div>`;
}

function comparison(keys, results) {
  const site = el("site").value;
  const decisions = keys.map(k => {
    const score = results[k].scores[2], cut = catalog.cuts[k], pos = score >= cut;
    const correct = pos === (catalog.samples[sid] === 2);
    return `<tr><td>${names[k[0]]}</td><td title="${score}">${pct(score)}</td><td title="${cut}">${pct(cut)}</td>
      <td><span class="outcome ${correct?"good":"bad"}">${correct?"✓":"×"} ${binary(pos)}</span></td></tr>`;
  }).join("");
  const metrics = keys.map(k => {
    const m = catalog.metrics[k][site];
    return `<tr><td>${names[k[0]]}</td><td>${(m.accuracy*100).toFixed(2)}%</td><td>${(m.specificity*100).toFixed(2)}%</td><td>${fmt(m.auroc)}</td></tr>`;
  }).join("");
  return `<h3>Same image · Epoch ${epoch}</h3>
    <table><thead><tr><th>Model</th><th>TB score</th><th>Threshold</th><th>Prediction</th></tr></thead><tbody>${decisions}</tbody></table>
    <h3>Recorded cohort results · ${sites[site]} (n = ${catalog.metrics[keys[0]][site].n})</h3>
    <table><thead><tr><th>Model</th><th>Accuracy</th><th>Specificity</th><th>AUROC</th></tr></thead><tbody>${metrics}</tbody></table>
    <p class="note">H and A trained on TBX11K. B also trained on other images from Shenzhen and Montgomery.</p>`;
}

async function render() {
  const selection = [uploaded || sid, mode, epoch, comparing ? "all" : el("model").value];
  if (lastSelection && selection.every((value,i) => value === lastSelection[i])) return;
  lastSelection = selection;
  const token = ++request;
  showMode();
  const keys = (comparing ? ["H","A","B"] : [el("model").value]).map(m => m+epoch);
  const query = "?id="+encodeURIComponent(sid);
  el("notice").textContent = "";
  el("result").textContent = mode === "live" ? "Running live inference on CPU…" : "Loading recorded results…";
  try {
    if (mode === "live") {
      await new Promise(resolve => setTimeout(resolve, 60));
      if (token !== request) return;
    }
    let data;
    if (uploaded) {
      const response = await fetch("/upload?model="+keys[0], {method:"POST", body:uploaded});
      if (!response.ok) throw new Error(response.status === 400 || response.status === 413
        ? "Choose a valid single-frame PNG or JPEG under 16 MiB and at most 20 megapixels."
        : "Upload inference unavailable. Retry Live inference or select a preset.");
      data = await response.json();
    } else if (mode === "live") {
      try {
        data = await get("/live"+query+"&models="+keys.join(","));
      } catch {
        if (token !== request) return;
        lastSelection = null;
        mode = "recorded";
        showMode();
        el("notice").textContent = "Live inference unavailable. Showing recorded results for this image.";
      }
    }
    if (!data) {
      const saved = offline ? offline.results[sid] : await get("/recorded"+query);
      data = Object.fromEntries(keys.map(k => [k,{scores:saved[k]}]));
    }
    if (token !== request) return;
    const runtime = mode === "live" ? Math.round(keys.reduce((sum,k) => sum+data[k].ms,0))+" ms · CPU forward" : "Matched holdout";
    const source = mode === "live" ? "Live inference" : offline ? "Recorded results · Offline" : "Recorded results";
    el("result").innerHTML = `<div class="meta"><span class="source">${source}</span><span>${runtime}</span></div>` +
      (comparing ? comparison(keys,data) : details(keys[0],data[keys[0]].scores));
  } catch (error) {
    if (token === request) lastSelection = null;
    if (token === request) el("result").textContent = uploaded ? (error.message || "Live backend unavailable") : "Results unavailable. Open Offline.html for the four saved examples.";
  }
}

async function start() {
  const fileInput = el("file");
  function upload(file) {
    if (!file || offline) return;
    if (!file.size || file.size > 16*1024*1024 || !/\.(png|jpe?g)$/i.test(file.name)) {
      el("notice").textContent = "Choose a PNG or JPEG up to 16 MiB.";
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    uploaded = file;
    preview = URL.createObjectURL(file);
    mode = "live";
    comparing = false;
    el("site").selectedIndex = el("sample").selectedIndex = -1;
    el("recorded").disabled = el("compare").disabled = true;
    el("reference").textContent = "Unlabeled upload";
    el("uploadHint").textContent = file.name;
    el("scan").hidden = el("missing").hidden = true;
    el("scan").alt = "Uploaded radiograph";
    el("scan").src = preview;
    for (const button of el("presets").children) button.setAttribute("aria-pressed","false");
    render();
  }
  el("browse").disabled = !!offline;
  el("browse").onclick = () => fileInput.click();
  fileInput.onchange = () => {upload(fileInput.files[0]); fileInput.value = "";};
  document.addEventListener("dragover", event => event.preventDefault());
  document.addEventListener("drop", event => {
    event.preventDefault();
    if (event.target.closest(".imageCard")) upload(event.dataTransfer.files[0]);
  });
  catalog = offline || await get("/catalog");
  for (const [key,name] of Object.entries(sites)) el("site").add(new Option(name,key));
  el("scan").onload = () => {el("scan").hidden = false;};
  el("scan").onerror = () => {el("missing").hidden = false;};
  el("site").onchange = () => selectSample(Object.keys(catalog.samples).find(s => s.startsWith(el("site").value+":")));
  el("sample").onchange = () => selectSample(el("sample").value);
  el("model").onchange = render;
  el("compare").onclick = () => {comparing = !comparing; render();};
  el("live").disabled = !!offline;
  for (const id of ["recorded","live"]) el(id).onclick = () => {mode=id; render();};
  for (const button of el("epochs").children) button.onclick = () => {epoch=button.dataset.ep; render();};
  const labels = ["Healthy","TB-consistent","Normal","TB-consistent"];
  catalog.presets.forEach((id,i) => {
    const button = document.createElement("button");
    button.dataset.id = id;
    button.innerHTML = `<img alt=""><span>${sites[id.split(":")[0]]}<small>Case ${i+1} · ${labels[i]}</small></span>`;
    button.firstChild.src = imageURL(id);
    button.firstChild.onerror = () => {button.firstChild.hidden = true;};
    button.onclick = () => selectSample(id);
    el("presets").append(button);
  });
  selectSample(catalog.presets[0]);
}
start().catch(() => {el("notice").textContent = "Could not reach the demo server. Open Offline.html for recorded examples.";});

