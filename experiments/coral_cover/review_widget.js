// Source review widget (review_widget.py). Adapted from the earlier point review page (chat 15,
// scripts/review_app/index.html): canvas view with zoom / pan, probability bands, point verdicts by key.
// All data comes from the kernel (no server): "source" loads a source's images and points, "load" one image and its
// maps; verdicts and notes are sent back and saved by the kernel.

const OUTCOME = {TP: "#39d353", FN: "#ffd400", FP: "#ff3b3b", TN: "#ffffff"};
const VERDICT = {model_wrong: ["M", "#e5484d"], annotation_wrong: ["A", "#30a46c"], ambiguous: ["?", "#e8a33d"]};
const MAP_KEYS = {"1": "call", "2": "live_hard", "3": "hard", "4": "live", "0": "none"};
const MAP_COLOR = {call: [0, 217, 255], live_hard: [255, 43, 214], hard: [255, 43, 214], live: [255, 43, 214]};
const FILTERS = {errors: "FP + FN", unreviewed: "unreviewed FP + FN", all: "all points"};
const ORDERS = {random: "random", error: "largest |model − annotation|", fn: "most FN", fp: "most FP"};
const OVERLAY_MAX = 1024;

const HTML = `
<div class="srv-app">
  <div class="srv-stage"><canvas></canvas><div class="srv-toast"></div></div>
  <div class="srv-side"><div class="srv-scroll">
    <h2>Source <span class="srv-k">[ ]</span></h2>
    <select data-el="source"></select>
    <div data-el="srcinfo" class="srv-small"></div>
    <div data-el="srccover" class="srv-cover"></div>
    <div data-el="tally" class="srv-cover srv-tally"></div>
    <details><summary>Error labels on the sample</summary><div data-el="errlabels"></div></details>
    <details><summary>Automatic diagnosis</summary><div data-el="auto" class="srv-small"></div></details>

    <h2>Image <span class="srv-k">n p</span></h2>
    <div class="srv-row"><span class="srv-muted">order</span><select data-el="order"></select></div>
    <div data-el="imginfo" class="srv-small"></div>
    <div class="srv-counts" data-el="counts"></div>
    <div class="srv-row srv-tags" data-el="tags"></div>
    <input data-el="imgnote" type="text" placeholder="note on this image (Enter saves)">

    <h2>Map <span class="srv-k">1 2 3 4 0</span></h2>
    <div class="srv-row" data-el="maps"></div>

    <h2>Points <span class="srv-k">← → e</span></h2>
    <div class="srv-row" data-el="filters"></div>
    <div data-el="pointinfo" class="srv-small srv-muted"></div>
    <div class="srv-verdicts">
      <button data-v="model_wrong" class="m" title="the annotation is right, the model's error is real"><kbd>m</kbd> model wrong</button>
      <button data-v="annotation_wrong" class="a" title="the model is right, the annotation is wrong"><kbd>a</kbd> annotation wrong</button>
      <button data-v="ambiguous" class="q" title="cannot tell from the image"><kbd>?</kbd> ambiguous</button>
      <button data-v="" title="remove the verdict"><kbd>u</kbd> clear</button>
    </div>

    <h2>Verdict for this source</h2>
    <select data-el="category"></select>
    <textarea data-el="reason" placeholder="why does the model differ from this source?"></textarea>
    <div class="srv-row"><button data-el="savesrc" class="srv-primary">save source reason</button><span data-el="srcstatus" class="srv-small"></span></div>

    <h2>Progress</h2>
    <div data-el="progress" class="srv-small"></div>
    <div class="srv-bar"><div data-el="progbar"></div></div>
    <div data-el="imglist" class="srv-imglist"></div>

    <h2>Keys</h2>
    <table class="srv-keys">
      <tr><td><kbd>→</kbd> <kbd>Tab</kbd> / <kbd>←</kbd></td><td>next / previous point (then image)</td></tr>
      <tr><td><kbd>m</kbd> <kbd>a</kbd> <kbd>?</kbd> <kbd>u</kbd></td><td>verdict and next point / clear</td></tr>
      <tr><td><kbd>n</kbd> <kbd>p</kbd></td><td>next / previous image</td></tr>
      <tr><td><kbd>[</kbd> <kbd>]</kbd></td><td>previous / next source</td></tr>
      <tr><td><kbd>t</kbd></td><td>cycle the image tag</td></tr>
      <tr><td><kbd>1</kbd>–<kbd>4</kbd> <kbd>0</kbd></td><td>map: call, P(scl)×P(live), P(scl), P(live), none</td></tr>
      <tr><td><kbd>z</kbd> <kbd>f</kbd></td><td>zoom on point / fit; wheel zooms, drag pans</td></tr>
      <tr><td><kbd>l</kbd> <kbd>e</kbd></td><td>labels on all points / point filter</td></tr>
    </table>
    <div class="srv-legend">
      <span><i style="background:${OUTCOME.TP}"></i>TP</span><span><i style="background:${OUTCOME.FN}"></i>FN: model misses</span>
      <span><i style="background:${OUTCOME.FP}"></i>FP: model only</span><span><i style="background:#fff"></i>TN</span>
      <span><i style="background:rgb(0,217,255)"></i>map 1: model call</span><span><i style="background:rgb(255,43,214)"></i>maps 2–4: P bands .25/.5/.75</span>
    </div>
  </div></div>
</div>`;

function makeIO(model) {
  let next = 0;
  const pending = new Map();
  model.on("msg:custom", (msg) => {
    const p = pending.get(msg.req);
    if (!p) return;
    pending.delete(msg.req);
    if (msg.ok) p.resolve(msg); else p.reject(new Error(msg.error || "kernel error"));
  });
  return (content) => new Promise((resolve, reject) => {
    const req = ++next;
    pending.set(req, {resolve, reject});
    model.send({...content, req});
    setTimeout(() => { if (pending.delete(req)) reject(new Error("no reply from the kernel")); }, 60000);
  });
}

function render({model, el}) {
  el.innerHTML = `<div class="srv-root" tabindex="0">${HTML}</div>`;
  const root = el.querySelector(".srv-root");
  root.style.setProperty("--srv-height", model.get("height") + "px");
  const q = (name) => root.querySelector(`[data-el="${name}"]`);
  const stage = root.querySelector(".srv-stage"), cv = root.querySelector("canvas"), ctx = cv.getContext("2d");
  const request = makeIO(model);
  const sources = model.get("sources"), bands = model.get("bands"), mapNames = model.get("maps");

  const S = {
    si: 0, imgs: [], pts: {}, i: 0, img: null, overlays: {}, sel: -1, filter: "errors", map: "call", order: "random",
    labels: false, view: {s: 1, tx: 0, ty: 0}, fitS: 1, cache: new Map(), reviews: {...model.get("reviews")},
    notes: {...model.get("image_notes")}, loadingSource: null,
  };
  const src = () => sources[S.si];
  const meta = () => S.imgs[S.i];
  const store = (k, v) => { try { localStorage.setItem("srv:" + k, v); } catch (e) {} };
  const recall = (k) => { try { return localStorage.getItem("srv:" + k); } catch (e) { return null; } };
  const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const pct = (v) => (v == null || Number.isNaN(v) ? "–" : `${(100 * v).toFixed(0)}%`);

  function toast(msg) {
    const t = root.querySelector(".srv-toast"); t.textContent = msg; t.classList.add("show");
    clearTimeout(toast.h); toast.h = setTimeout(() => t.classList.remove("show"), 1500);
  }

  // ------------------------------------------------------------------ data
  const verdictOf = (iid, p) => S.reviews[iid + ":" + p.idx] || "";
  const isError = (p) => p.outcome === "FP" || p.outcome === "FN";
  function navOrder() {
    const m = meta(); if (!m) return [];
    const iid = m.image_id, pts = S.pts[iid] || [];
    let sel = pts;
    if (S.filter === "errors") sel = pts.filter(isError);
    if (S.filter === "unreviewed") sel = pts.filter((p) => isError(p) && !verdictOf(iid, p));
    return sel.slice().sort((a, b) => a.row - b.row || a.col - b.col).map((p) => p.idx);
  }
  function sortImages(imgs) {
    const key = {random: null, error: (m) => Math.abs(m.model - m.truth), fn: (m) => m.FN, fp: (m) => m.FP}[S.order];
    return key ? imgs.slice().sort((a, b) => key(b) - key(a)) : imgs.slice();
  }

  const loadEl = (src) => new Promise((ok, fail) => { const im = new Image(); im.onload = () => ok(im); im.onerror = fail; im.src = src; });

  function buildOverlay(mapImg, W, H, kind) {
    // Upsample bilinearly, shade in bands with band edges as lines (the call map: one band, 0.5–1).
    const k = Math.min(1, OVERLAY_MAX / Math.max(W, H)), ow = Math.round(W * k), oh = Math.round(H * k);
    const c = document.createElement("canvas"); c.width = ow; c.height = oh;
    const x = c.getContext("2d", {willReadFrequently: true});
    x.imageSmoothingEnabled = true; x.imageSmoothingQuality = "high";
    x.drawImage(mapImg, 0, 0, ow, oh);
    const d = x.getImageData(0, 0, ow, oh), px = d.data, n = ow * oh;
    const bs = kind === "call" ? [[0.5, 1.0, 0.33]] : bands, col = MAP_COLOR[kind], band = new Uint8Array(n);
    for (let j = 0; j < n; j++) {
      const v = px[4 * j] / 255; let b = 0;
      for (let t = 0; t < bs.length; t++) if (v >= bs[t][0]) b = t + 1;
      band[j] = b;
    }
    for (let j = 0; j < n; j++) {
      const b = band[j], xx = j % ow;
      const edge = b > 0 && ((xx + 1 < ow && band[j + 1] < b) || (xx > 0 && band[j - 1] < b) ||
        (j + ow < n && band[j + ow] < b) || (j - ow >= 0 && band[j - ow] < b));
      px[4 * j] = col[0]; px[4 * j + 1] = col[1]; px[4 * j + 2] = col[2];
      px[4 * j + 3] = edge ? 210 : b ? Math.round(255 * bs[b - 1][2]) : 0;
    }
    x.putImageData(d, 0, 0);
    return c;
  }

  function fetchImage(m) {
    const key = src().source_id + ":" + m.image_id;
    if (S.cache.has(key)) return S.cache.get(key);
    const p = (async () => {
      const r = await request({type: "load", source_id: src().source_id, image_id: m.image_id});
      const img = await loadEl(r.image), overlays = {};
      for (const kind of Object.keys(mapNames)) overlays[kind] = buildOverlay(await loadEl(r.maps[kind]), m.W, m.H, kind);
      return {img, overlays};
    })();
    p.catch(() => S.cache.delete(key));
    S.cache.set(key, p);
    if (S.cache.size > 10) S.cache.delete(S.cache.keys().next().value);
    return p;
  }

  async function gotoSource(si, imageId = null) {
    if (si < 0 || si >= sources.length) { toast(si < 0 ? "first source" : "last source"); return; }
    S.si = si; store("source", String(sources[si].source_id)); S.loadingSource = si;
    S.img = null; draw();
    toast(`loading source ${sources[si].source_id}…`);
    const r = await request({type: "source", source_id: sources[si].source_id});
    if (S.loadingSource !== si) return;
    S.pts = r.points; S.imgs = sortImages(r.images); S.corrected = r.corrected; S.tallyAll = r.tally_all;
    const s = src();
    q("source").value = String(si);
    q("category").value = s.note.category || "";
    q("reason").value = s.note.reason || "";
    q("srcstatus").textContent = s.note.updated ? `saved ${s.note.updated}` : "";
    const j = imageId == null ? 0 : Math.max(0, S.imgs.findIndex((m) => String(m.image_id) === String(imageId)));
    await gotoImage(j);
  }

  async function gotoImage(i, which = "first") {
    if (!S.imgs.length) return;
    if (i < 0 || i >= S.imgs.length) { toast(i < 0 ? "first image of this source" : "last image of this source"); return; }
    S.i = i; store("image", String(meta().image_id));
    const m = meta(), got = await fetchImage(m);
    if (meta() !== m) return;  // a later navigation won
    S.img = got.img; S.overlays = got.overlays;
    const order = navOrder();
    S.sel = order.length ? (which === "last" ? order[order.length - 1] : order[0]) : -1;
    const note = S.notes[String(m.image_id)] || {};
    q("imgnote").value = note.note || "";
    fit(); renderSide(); draw();
    for (const j of [i + 1, i - 1]) if (j >= 0 && j < S.imgs.length) fetchImage(S.imgs[j]);  // prefetch
  }

  // ------------------------------------------------------------------ view
  function resize() {
    const dpr = globalThis.devicePixelRatio || 1, r = stage.getBoundingClientRect();
    cv.width = Math.round(r.width * dpr); cv.height = Math.round(r.height * dpr);
    draw();
  }
  function fit() {
    const m = meta(); if (!m) return;
    const r = stage.getBoundingClientRect(), s = Math.min(r.width / m.W, r.height / m.H) * 0.98;
    S.fitS = s; S.view = {s, tx: (r.width - m.W * s) / 2, ty: (r.height - m.H * s) / 2};
  }
  function centerOn(p, s = S.view.s) {
    const r = stage.getBoundingClientRect();
    S.view = {s, tx: r.width / 2 - p.col * s, ty: r.height / 2 - p.row * s};
  }
  function ensureVisible(p) {
    if (S.view.s <= S.fitS * 1.2) return;
    const r = stage.getBoundingClientRect(), x = p.col * S.view.s + S.view.tx, y = p.row * S.view.s + S.view.ty;
    if (x < r.width * 0.2 || x > r.width * 0.8 || y < r.height * 0.2 || y > r.height * 0.8) centerOn(p);
  }
  const pointById = (idx) => (S.pts[meta().image_id] || [])[idx];

  function pill(x, y, text, color) {
    ctx.font = "600 11px system-ui, sans-serif";
    const w = ctx.measureText(text).width + 8;
    ctx.fillStyle = color; ctx.beginPath(); ctx.roundRect(x, y - 8, w, 16, 4); ctx.fill();
    ctx.fillStyle = "#fff"; ctx.fillText(text, x + 4, y + 4);
  }
  function label(x, y, lines) {
    ctx.font = "11px system-ui, sans-serif";
    const w = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 8, h = 14 * lines.length + 4;
    ctx.fillStyle = "rgba(255,255,255,0.88)"; ctx.beginPath(); ctx.roundRect(x - w / 2, y, w, h, 4); ctx.fill();
    ctx.fillStyle = "#111"; ctx.textAlign = "center";
    lines.forEach((l, k) => ctx.fillText(l, x, y + 13 + 14 * k));
    ctx.textAlign = "left";
  }

  function draw() {
    const dpr = globalThis.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!S.img) return;
    const m = meta(), {s, tx, ty} = S.view;
    ctx.save(); ctx.translate(tx, ty); ctx.scale(s, s);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(S.img, 0, 0, m.W, m.H);
    if (S.map !== "none") ctx.drawImage(S.overlays[S.map], 0, 0, m.W, m.H);
    ctx.restore();
    const iid = m.image_id, pts = S.pts[iid] || [], nav = new Set(navOrder());
    const r = Math.max(4, Math.min(9, 6 * Math.sqrt(s / S.fitS)));
    for (const p of pts) {
      const x = p.col * s + tx, y = p.row * s + ty, v = verdictOf(iid, p), tn = p.outcome === "TN";
      ctx.globalAlpha = nav.has(p.idx) || S.filter === "all" ? 1 : 0.55;
      ctx.beginPath(); ctx.arc(x, y, tn ? r * 0.6 : r, 0, 2 * Math.PI);
      ctx.fillStyle = OUTCOME[p.outcome]; ctx.fill();
      ctx.lineWidth = 1.5; ctx.strokeStyle = "#000"; ctx.stroke();
      ctx.globalAlpha = 1;
      if (isError(p) || v) pill(x + r + (p.idx === S.sel ? 13 : 3), y, v ? `${p.outcome} ${VERDICT[v][0]}` : p.outcome,
        v ? VERDICT[v][1] : "rgba(20,20,22,0.85)");
      if (S.labels && p.idx !== S.sel) label(x, y + r + 3, [p.label]);
    }
    const sp = S.sel >= 0 ? pointById(S.sel) : null;
    if (sp) {
      const x = sp.col * s + tx, y = sp.row * s + ty;
      ctx.lineWidth = 4; ctx.strokeStyle = "rgba(0,0,0,0.7)"; ctx.beginPath(); ctx.arc(x, y, r + 9, 0, 2 * Math.PI); ctx.stroke();
      ctx.lineWidth = 2; ctx.strokeStyle = "#fff"; ctx.beginPath(); ctx.arc(x, y, r + 9, 0, 2 * Math.PI); ctx.stroke();
      label(x, y + r + 12, [sp.label]);
    }
  }

  // ------------------------------------------------------------------ side panel
  function imageStats(m) {
    const pts = S.pts[m.image_id] || [], rev = {FP: 0, FN: 0};
    for (const p of pts) if (isError(p) && verdictOf(m.image_id, p)) rev[p.outcome]++;
    return {rev, errors: m.FP + m.FN, reviewed: rev.FP + rev.FN};
  }

  function renderSource() {
    const s = src(), c = S.corrected || {}, sm = s.summary;
    q("srcinfo").innerHTML = `<b>${esc(s.name)}</b> · ${esc(s.region)} · ${s.images} images in total<br>
      bias (all images, all pixels) <b>${s.bias_pp > 0 ? "+" : ""}${s.bias_pp} pp</b>`;
    q("srccover").innerHTML = `<div>sample of ${sm.images} images, ${sm.points} points</div>
      <table><tr><td>annotations</td><td>${sm.truth_pct}%</td><td>model at points</td><td>${sm.model_points_pct}%</td></tr>
      <tr><td>after your verdicts</td><td><b>${c.corrected_truth_pct ?? "–"}%</b></td><td>model all pixels</td><td>${sm.model_all_pixels_pct}%</td></tr>
      <tr><td>FP points</td><td>${sm.FP_pct}%</td><td>FN points</td><td>${sm.FN_pct}%</td></tr></table>
      <div class="srv-muted">"after your verdicts": annotation cover with the points you marked <i>annotation wrong</i> flipped (${c.flipped_points ?? 0} so far).</div>`;
    q("errlabels").innerHTML = `<table class="srv-err">${s.error_labels.map((e) => `<tr><td class="${e.outcome}">${e.outcome}</td>
      <td>${esc(e.label)}</td><td>${e.points}</td><td class="srv-muted">GT scl. ${esc(e.gt_scleractinia)}, live ${esc(e.gt_live)}</td>
      <td class="srv-muted">${esc(e.predicted_order)}, P(live) ${e.mean_p_live}</td></tr>`).join("")}</table>`;
    q("auto").innerHTML = `<b>${esc(s.category)}</b><br>${esc(s.likely_reason)}`;
  }

  function renderTally() {
    // This source: every FP / FN point of the sample, by verdict; all sources: the saved verdicts.
    const t = {FP: {model_wrong: 0, annotation_wrong: 0, ambiguous: 0, "": 0}, FN: {model_wrong: 0, annotation_wrong: 0, ambiguous: 0, "": 0}};
    for (const [iid, pts] of Object.entries(S.pts)) for (const p of pts) if (isError(p)) t[p.outcome][verdictOf(iid, p)]++;
    const cols = [["model_wrong", "model wrong"], ["annotation_wrong", "annot. wrong"], ["ambiguous", "ambig."]];
    const row = (o, c, open) => `<tr><td class="${o}">${o}</td>${cols.map(([k]) => `<td>${c[k]}</td>`).join("")}${open === null ? "" : `<td class="srv-muted">${open}</td>`}</tr>`;
    const share = (c) => { const n = c.model_wrong + c.annotation_wrong; return n ? ` · ${Math.round((100 * c.model_wrong) / n)}% model wrong` : ""; };
    const all = S.tallyAll || {FP: {}, FN: {}}, z = (c) => ({model_wrong: c.model_wrong || 0, annotation_wrong: c.annotation_wrong || 0, ambiguous: c.ambiguous || 0});
    q("tally").innerHTML = `<table class="srv-err"><tr class="srv-muted"><td>this source</td>${cols.map(([, l]) => `<td>${l}</td>`).join("")}<td>open</td></tr>
      ${row("FP", t.FP, t.FP[""])}${row("FN", t.FN, t.FN[""])}</table>
      <div class="srv-muted">FP${share(t.FP)} &nbsp; FN${share(t.FN)}</div>
      <table class="srv-err" style="margin-top:6px"><tr class="srv-muted"><td>all sources</td>${cols.map(([, l]) => `<td>${l}</td>`).join("")}</tr>
      ${row("FP", z(all.FP), null)}${row("FN", z(all.FN), null)}</table>`;
  }

  function renderSide() {
    renderSource(); renderTally();
    const m = meta(); if (!m) return;
    const st = imageStats(m);
    q("imginfo").innerHTML = `<b>${S.i + 1} / ${S.imgs.length}</b> · image ${m.image_id} · ${m.n_points} points<br>
      <span class="srv-muted">live hard coral: annotations ${pct(m.truth)} · model at points ${pct(m.model_points)} · all pixels ${pct(m.model)}</span>`;
    q("counts").innerHTML = ["TP", "FP", "FN", "TN"].map((k) =>
      `<div><b style="color:${k === "TN" ? "#ccc" : OUTCOME[k]}">${m[k]}</b><span>${k}${k === "FP" || k === "FN" ? ` ${st.rev[k]}✓` : ""}</span></div>`).join("");
    const tag = (S.notes[String(m.image_id)] || {}).tag || model.get("image_tags")[0];
    q("tags").innerHTML = model.get("image_tags").map((t) => `<button data-tag="${esc(t)}" class="${t === tag ? "on" : ""}">${esc(t)}</button>`).join("");
    q("maps").innerHTML = Object.entries(MAP_KEYS).map(([key, kind]) =>
      `<button data-map="${kind}" class="${S.map === kind ? "on" : ""}" title="${esc(kind === "none" ? "no map" : mapNames[kind])}">${key} ${kind === "none" ? "none" : kind === "call" ? "call" : esc(mapNames[kind])}</button>`).join("");
    q("filters").innerHTML = Object.entries(FILTERS).map(([k, lab]) => `<button data-filter="${k}" class="${S.filter === k ? "on" : ""}">${lab}</button>`).join("");
    renderPoint(); renderProgress();
  }

  const CODE = {0: "not given", 1: "no", 2: "yes"};  // concept codes from configs/class_to_concepts.csv

  function renderPoint() {
    const p = S.sel >= 0 ? pointById(S.sel) : null, box = q("pointinfo");
    root.querySelectorAll(".srv-verdicts button").forEach((b) => b.classList.remove("on"));
    if (!p) { box.innerHTML = navOrder().length ? "Click a point or press <kbd>→</kbd>." : "No points with this filter. <kbd>n</kbd> next image."; return; }
    const v = verdictOf(meta().image_id, p);
    box.classList.remove("srv-muted");
    box.innerHTML = `<table>
      <tr><td>label</td><td><b>${esc(p.label)}</b></td></tr>
      <tr><td>annotation</td><td>${p.gt ? "live hard coral" : "not live hard coral"}</td></tr>
      <tr><td>GT scleractinia</td><td>${CODE[p.hard_code]}</td></tr>
      <tr><td>GT live</td><td>${CODE[p.live_code]}${p.hard_code === 0 && p.live_code === 0 ? ' <span class="srv-muted">(label may be unmapped)</span>' : ""}</td></tr>
      <tr><td>model</td><td>${p.pred ? "live hard coral" : "not"} · <b style="color:${OUTCOME[p.outcome] === "#ffffff" ? "#ccc" : OUTCOME[p.outcome]}">${p.outcome}</b></td></tr>
      <tr><td>order argmax</td><td>${esc(p.pred_order)}</td></tr>
      <tr><td>P(scleractinia)</td><td>${p.p_scl.toFixed(2)}</td></tr>
      <tr><td>P(live)</td><td>${p.p_live.toFixed(2)}</td></tr>
      <tr><td>verdict</td><td>${v ? `<b style="color:${VERDICT[v][1]}">${v.replace("_", " ")}</b>` : `<span class="srv-muted">${isError(p) ? "not reviewed" : "kept (" + p.outcome + ")"}</span>`}</td></tr>
    </table>`;
    if (v) root.querySelector(`.srv-verdicts button[data-v="${v}"]`).classList.add("on");
  }

  function renderProgress() {
    let errors = 0, reviewed = 0;
    const rows = S.imgs.map((m, i) => {
      const st = imageStats(m), tag = (S.notes[String(m.image_id)] || {}).tag;
      errors += st.errors; reviewed += st.reviewed;
      const done = st.errors > 0 && st.reviewed === st.errors;
      return `<div data-i="${i}" class="${i === S.i ? "cur" : ""}"><span>${m.image_id}${tag && tag !== "–" ? ` <span class="srv-tag">${esc(tag)}</span>` : ""}</span>
        <span class="${done ? "done" : "srv-muted"}">${st.errors ? `${st.reviewed}/${st.errors}${done ? " ✓" : ""}` : "no errors"}</span></div>`;
    });
    q("progress").innerHTML = `${reviewed} of ${errors} FP + FN points reviewed in this source`;
    q("progbar").style.width = errors ? `${(100 * reviewed) / errors}%` : "0";
    q("imglist").innerHTML = rows.join("");
  }

  // ------------------------------------------------------------------ actions
  function select(idx) {
    S.sel = idx;
    const p = pointById(idx);
    if (p) ensureVisible(p);
    renderPoint(); draw();
  }
  function step(dir) {
    const order = navOrder(), pos = order.indexOf(S.sel);
    const nxt = pos < 0 ? (dir > 0 ? 0 : order.length - 1) : pos + dir;
    if (nxt >= 0 && nxt < order.length) return select(order[nxt]);
    if (dir > 0 && S.i + 1 < S.imgs.length) return gotoImage(S.i + 1, "first");
    if (dir < 0 && S.i > 0) return gotoImage(S.i - 1, "last");
    toast(dir > 0 ? "last point of this source" : "first point");
  }

  async function setVerdict(verdict) {
    const p = S.sel >= 0 ? pointById(S.sel) : null;
    if (!p) return;
    const m = meta(), key = m.image_id + ":" + p.idx, before = navOrder(), pos = before.indexOf(p.idx);
    const body = {source_id: src().source_id, image_id: m.image_id, idx: p.idx, row: p.row, col: p.col, label: p.label,
      gt: p.gt ? 1 : 0, pred: p.pred ? 1 : 0, outcome: p.outcome, verdict};
    let r;
    try { r = await request({type: "verdict", body}); } catch (e) { toast("not saved: " + e.message); return; }
    if (verdict) S.reviews[key] = verdict; else delete S.reviews[key];
    S.corrected = r.corrected; S.tallyAll = r.tally_all;
    renderSide();
    if (!verdict) { draw(); return; }
    const order = navOrder(), after = before.slice(pos + 1).find((idx) => order.includes(idx));
    if (after !== undefined) select(after);
    else if (S.i + 1 < S.imgs.length) gotoImage(S.i + 1, "first");
    else { draw(); toast("last image of this source"); }
  }

  async function saveImageNote(tag = null) {
    const m = meta(); if (!m) return;
    const cur = S.notes[String(m.image_id)] || {};
    const note = {tag: tag ?? cur.tag ?? model.get("image_tags")[0], note: q("imgnote").value};
    try { await request({type: "image_note", source_id: src().source_id, image_id: m.image_id, ...note}); }
    catch (e) { toast("not saved: " + e.message); return; }
    S.notes[String(m.image_id)] = note;
    renderSide(); toast(`image ${m.image_id}: ${note.tag}${note.note ? " · note saved" : ""}`);
  }

  async function saveSource() {
    const s = src(), body = {category: q("category").value, reason: q("reason").value};
    try { await request({type: "source_note", source_id: s.source_id, ...body}); }
    catch (e) { toast("not saved: " + e.message); return; }
    s.note = {...body, updated: new Date().toLocaleString()};
    q("srcstatus").textContent = "saved"; toast(`source ${s.source_id} saved`);
  }

  function hit(mx, my) {
    const {s, tx, ty} = S.view, pts = S.pts[meta().image_id] || [];
    let best = -1, bd = 14 * 14;
    for (const p of pts) {
      const dx = p.col * s + tx - mx, dy = p.row * s + ty - my, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = p.idx; }
    }
    return best;
  }

  // ------------------------------------------------------------------ events
  q("source").innerHTML = sources.map((s, i) => `<option value="${i}">${s.source_id} · ${esc(s.region)} · ${s.bias_pp > 0 ? "+" : ""}${s.bias_pp} pp${s.note.category ? " ✓" : ""}</option>`).join("");
  q("order").innerHTML = Object.entries(ORDERS).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
  q("category").innerHTML = model.get("categories").map((c) => `<option value="${esc(c)}">${c ? esc(c) : "– choose a category –"}</option>`).join("");
  q("source").addEventListener("change", (e) => gotoSource(Number(e.target.value)));
  q("order").addEventListener("change", (e) => {
    S.order = e.target.value; const id = meta() && meta().image_id;
    S.imgs = sortImages(S.imgs); gotoImage(0); if (id) store("image", String(id));
  });
  q("savesrc").addEventListener("click", saveSource);
  q("imgnote").addEventListener("keydown", (e) => { if (e.key === "Enter") { saveImageNote(); e.target.blur(); } });

  let drag = null;
  const onMove = (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) { drag.moved = true; stage.classList.add("dragging"); }
    if (drag.moved) { S.view.tx = drag.tx + dx; S.view.ty = drag.ty + dy; draw(); }
  };
  const onUp = (e) => {
    if (drag && !drag.moved && e.target === cv && S.img) {
      const r = stage.getBoundingClientRect(), idx = hit(e.clientX - r.left, e.clientY - r.top);
      if (idx >= 0) select(idx);
    }
    drag = null; stage.classList.remove("dragging");
  };
  stage.addEventListener("mousedown", (e) => { root.focus({preventScroll: true}); drag = {x: e.clientX, y: e.clientY, tx: S.view.tx, ty: S.view.ty, moved: false}; });
  globalThis.addEventListener("mousemove", onMove);
  globalThis.addEventListener("mouseup", onUp);
  stage.addEventListener("wheel", (e) => {
    if (!S.img) return;
    e.preventDefault();
    const r = stage.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const f = Math.exp(-e.deltaY * 0.0015), s = Math.min(S.fitS * 25, Math.max(S.fitS * 0.5, S.view.s * f)), k = s / S.view.s;
    S.view = {s, tx: mx - (mx - S.view.tx) * k, ty: my - (my - S.view.ty) * k};
    draw();
  }, {passive: false});

  root.addEventListener("click", (e) => {
    const b = e.target.closest("button, .srv-imglist > div");
    if (!b || b.dataset.el === "savesrc") return;
    if (b.dataset.map) { S.map = b.dataset.map; renderSide(); draw(); }
    else if (b.dataset.filter) { S.filter = b.dataset.filter; const o = navOrder(); if (!o.includes(S.sel)) S.sel = o.length ? o[0] : -1; renderSide(); draw(); }
    else if (b.dataset.v !== undefined) setVerdict(b.dataset.v);
    else if (b.dataset.tag !== undefined) saveImageNote(b.dataset.tag);
    else if (b.dataset.i !== undefined) gotoImage(Number(b.dataset.i));
    if (b.tagName === "BUTTON") b.blur();
    root.focus({preventScroll: true});
  });

  root.addEventListener("keydown", (e) => {
    const tgt = e.target.tagName;
    if (tgt === "INPUT" || tgt === "TEXTAREA" || tgt === "SELECT") { e.stopPropagation(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    e.stopPropagation();  // keep notebook shortcuts (a, m, ...) from firing while the widget has focus
    const k = e.key;
    if (k === "ArrowRight" || (k === "Tab" && !e.shiftKey)) { e.preventDefault(); step(1); }
    else if (k === "ArrowLeft" || (k === "Tab" && e.shiftKey)) { e.preventDefault(); step(-1); }
    else if (k === "n" || k === "PageDown") gotoImage(S.i + 1);
    else if (k === "p" || k === "PageUp") gotoImage(S.i - 1);
    else if (k === "]") gotoSource(S.si + 1);
    else if (k === "[") gotoSource(S.si - 1);
    else if (k === "m") setVerdict("model_wrong");
    else if (k === "a") setVerdict("annotation_wrong");
    else if (k === "?" || k === "/") setVerdict("ambiguous");
    else if (k === "u") setVerdict("");
    else if (k === "t") {
      const tags = model.get("image_tags"), cur = (S.notes[String(meta().image_id)] || {}).tag || tags[0];
      saveImageNote(tags[(tags.indexOf(cur) + 1) % tags.length]);
    }
    else if (k in MAP_KEYS) { S.map = MAP_KEYS[k]; renderSide(); draw(); }
    else if (k === "f") { fit(); draw(); }
    else if (k === "z") {
      const p = S.sel >= 0 ? pointById(S.sel) : null;
      if (S.view.s > S.fitS * 1.5 || !p) fit(); else centerOn(p, S.fitS * 4);
      draw();
    }
    else if (k === "l") { S.labels = !S.labels; draw(); }
    else if (k === "e") {
      const keys = Object.keys(FILTERS); S.filter = keys[(keys.indexOf(S.filter) + 1) % keys.length];
      const o = navOrder(); if (!o.includes(S.sel)) S.sel = o.length ? o[0] : -1;
      renderSide(); draw(); toast("points: " + FILTERS[S.filter]);
    }
  });

  const ro = new ResizeObserver(() => { if (S.img) fit(); resize(); });
  ro.observe(stage);
  resize();
  const lastSrc = recall("source"), si = Math.max(0, sources.findIndex((s) => String(s.source_id) === lastSrc));
  gotoSource(si, si >= 0 && String(sources[si].source_id) === lastSrc ? recall("image") : null);
  return () => { ro.disconnect(); globalThis.removeEventListener("mousemove", onMove); globalThis.removeEventListener("mouseup", onUp); };
}

export default {render};
