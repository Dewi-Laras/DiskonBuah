"use strict";
/* FruitSense — frontend.
   Seluruh perhitungan fuzzy dilakukan backend (fuzzy_engine.py);
   file ini hanya menampilkan hasilnya. */

const $ = (s) => document.querySelector(s);
const el = {
  form: $("#form"), image: $("#image"), preview: $("#preview"), placeholder: $("#placeholder"),
  dropzone: $("#dropzone"), message: $("#message"), submit: $("#submit"), price: $("#price"),
  score: $("#score"), scoreOut: $("#scoreOut"),
};

const rupiah = (n) => new Intl.NumberFormat("id-ID", { style: "currency", currency: "IDR", maximumFractionDigits: 0 }).format(n);
const pct = (n) => Number(n).toLocaleString("id-ID", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const ID = { Fresh: "Segar", Degrading: "Menurun", Rotten: "Busuk" };
const COLOR_IN = { rendah: "#ef6f62", menurun: "#e5a532", segar: "#4fae6f" };
const COLOR_OUT = { tidak_ada: "#4fae6f", sedang: "#e5a532", tinggi: "#ef6f62" };

const state = { cfg: null, detections: [], selected: null, seq: 0, timer: null };

/* ---------- util ---------- */
async function getJSON(url) {
  const r = await fetch(url);
  const d = await r.json();
  if (!r.ok) throw new Error(d.error || "Permintaan gagal.");
  return d;
}
const setMsg = (t, err = false) => { el.message.textContent = t; el.message.classList.toggle("err", err); };
const labelOf = (key) => {
  const all = [...state.cfg.input_sets, ...state.cfg.output_sets];
  return (all.find((s) => s.key === key) || {}).label || key;
};

/* ---------- unggah & pratinjau ---------- */
function previewFile(file) {
  if (!file) return;
  const r = new FileReader();
  r.onload = (e) => { el.preview.src = e.target.result; el.preview.classList.remove("hide"); el.placeholder.classList.add("hide"); };
  r.readAsDataURL(file);
}
el.image.addEventListener("change", () => previewFile(el.image.files[0]));
["dragenter", "dragover"].forEach((ev) => el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => el.dropzone.addEventListener(ev, () => el.dropzone.classList.remove("drag")));
el.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  const f = e.dataTransfer.files[0];
  if (!f) return;
  const dt = new DataTransfer(); dt.items.add(f); el.image.files = dt.files; previewFile(f);
});

/* ---------- grafik SVG ---------- */
const NS = "http://www.w3.org/2000/svg";
function frame(svg, W, H, m) {
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = "";
  return { W, H, m, iw: W - m.l - m.r, ih: H - m.t - m.b };
}
function add(svg, tag, attrs, text) {
  const n = document.createElementNS(NS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text != null) n.textContent = text;
  svg.appendChild(n);
  return n;
}
function axes(svg, f, xmax, ymax, xticks, yticks, yfmt = (v) => v, xunit = "") {
  const X = (v) => f.m.l + (v / xmax) * f.iw, Y = (v) => f.m.t + f.ih - (v / ymax) * f.ih;
  yticks.forEach((v) => {
    add(svg, "line", { x1: f.m.l, x2: f.m.l + f.iw, y1: Y(v), y2: Y(v), class: "grid" });
    add(svg, "text", { x: f.m.l - 6, y: Y(v) + 3, "text-anchor": "end" }, yfmt(v));
  });
  xticks.forEach((v) => add(svg, "text", { x: X(v), y: f.m.t + f.ih + 16, "text-anchor": "middle" }, v + xunit));
  add(svg, "line", { x1: f.m.l, x2: f.m.l + f.iw, y1: Y(0), y2: Y(0), class: "axis" });
  return { X, Y };
}
function plateauCenter(curve, xmax) {
  const top = curve.filter((p) => p[1] === 1).map((p) => p[0]);
  const c = top.length ? (top[0] + top[top.length - 1]) / 2 : xmax / 2;
  return Math.min(Math.max(c, xmax * 0.07), xmax * 0.93);   // jaga label tetap di dalam grafik
}
const pathOf = (pts, X, Y) => pts.map((p, i) => (i ? "L" : "M") + X(p[0]).toFixed(1) + " " + Y(p[1]).toFixed(1)).join(" ");

function drawInput(res) {
  const svg = $("#chartIn"), f = frame(svg, 480, 230, { l: 34, r: 12, t: 16, b: 26 });
  const { X, Y } = axes(svg, f, 100, 1, [0, 25, 50, 75, 100], [0, 0.5, 1], (v) => v.toFixed(1));
  state.cfg.input_sets.forEach((s) => {
    const on = res.memberships[s.key] > 0;
    add(svg, "path", { d: pathOf(s.curve, X, Y), class: "mf" + (on ? " on" : ""), stroke: COLOR_IN[s.key] });
    add(svg, "text", { x: X(plateauCenter(s.curve, 100)), y: Y(1) - 5, "text-anchor": "middle", fill: COLOR_IN[s.key], style: `fill:${COLOR_IN[s.key]};font-weight:700` }, s.label);
  });
  add(svg, "line", { x1: X(res.score), x2: X(res.score), y1: Y(1.05), y2: Y(0), class: "marker" });
  state.cfg.input_sets.forEach((s) => {
    const mu = res.memberships[s.key];
    if (mu <= 0) return;
    add(svg, "line", { x1: f.m.l, x2: X(res.score), y1: Y(mu), y2: Y(mu), stroke: COLOR_IN[s.key], "stroke-width": 1, "stroke-dasharray": "2 3" });
    add(svg, "circle", { cx: X(res.score), cy: Y(mu), r: 5.5, fill: COLOR_IN[s.key], stroke: "#fff", "stroke-width": 1.5 });
    const right = res.score < 70;
    add(svg, "text", { x: X(res.score) + (right ? 10 : -10), y: Y(mu) - 7, "text-anchor": right ? "start" : "end", class: "dot-label" }, "μ = " + mu.toFixed(2));
  });
}

function drawOutput(res) {
  const svg = $("#chartOut"), f = frame(svg, 480, 230, { l: 34, r: 12, t: 16, b: 26 });
  const { X, Y } = axes(svg, f, 50, 1, [0, 10, 20, 30, 40, 50], [0, 0.5, 1], (v) => v.toFixed(1), "%");
  state.cfg.output_sets.forEach((s) => {
    add(svg, "path", { d: pathOf(s.curve, X, Y), class: "mf", stroke: COLOR_OUT[s.key], "stroke-dasharray": "3 4", opacity: .45 });
    add(svg, "text", { x: X(plateauCenter(s.curve, 50)), y: Y(1) - 5, "text-anchor": "middle", style: `fill:${COLOR_OUT[s.key]};font-weight:700` }, s.label);
  });
  const a = res.aggregate;
  if (a.some((p) => p[1] > 0)) {
    const d = pathOf(a, X, Y);
    add(svg, "path", { d: `${d} L${X(a[a.length - 1][0])} ${Y(0)} L${X(a[0][0])} ${Y(0)} Z`, class: "agg", stroke: "none" });
    add(svg, "path", { d, fill: "none", stroke: "#7fd1a0", "stroke-width": 2.5 });
    add(svg, "line", { x1: X(res.centroid), x2: X(res.centroid), y1: Y(1), y2: Y(0), class: "cent" });
    const right = res.centroid < 30;
    add(svg, "text", { x: X(res.centroid) + (right ? 7 : -7), y: Y(0.93), "text-anchor": right ? "start" : "end", class: "cent-label" }, "z* = " + pct(res.centroid) + "%");
  }
}

function drawCurve(res) {
  const svg = $("#chartCurve"), f = frame(svg, 960, 300, { l: 42, r: 16, t: 14, b: 40 });
  const { X, Y } = axes(svg, f, 100, 50, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], [0, 10, 20, 30, 40, 50], (v) => v + "%");
  add(svg, "text", { x: f.m.l + f.iw / 2, y: f.H - 4, "text-anchor": "middle" }, "skor kesegaran →");
  add(svg, "path", { d: pathOf(state.cfg.fixed_curve, X, Y), fill: "none", stroke: "#e5a532", "stroke-width": 2.5, "stroke-dasharray": "7 5" });
  add(svg, "path", { d: pathOf(state.cfg.transfer, X, Y), fill: "none", stroke: "#7fd1a0", "stroke-width": 3.5 });
  add(svg, "line", { x1: X(res.score), x2: X(res.score), y1: Y(50), y2: Y(0), class: "marker" });
  add(svg, "circle", { cx: X(res.score), cy: Y(res.discount), r: 7, fill: "#fff", stroke: "#7fd1a0", "stroke-width": 3 });
  const right = res.score < 80;
  add(svg, "text", { x: X(res.score) + (right ? 12 : -12), y: Y(res.discount) - 10, "text-anchor": right ? "start" : "end", class: "cent-label" }, pct(res.discount) + "%");
}

/* ---------- render Fuzzy Lab ---------- */
function renderLab(res, detection) {
  drawInput(res); drawOutput(res); drawCurve(res);

  const memb = $("#memb");
  memb.innerHTML = "";
  state.cfg.input_sets.forEach((s) => {
    const d = document.createElement("div");
    const mu = res.memberships[s.key];
    d.style.color = COLOR_IN[s.key];
    d.classList.toggle("on", mu > 0);
    d.innerHTML = `<small>μ ${s.label}</small><b style="color:${mu > 0 ? "#fff" : "#6f8f7b"}">${mu.toFixed(2)}</b>`;
    memb.append(d);
  });

  const rules = $("#rules");
  rules.innerHTML = "";
  res.rules.forEach((r) => {
    const d = document.createElement("div");
    d.className = "rule" + (r.strength > 0 ? " fire" : "");
    d.innerHTML = `<div class="rule-top"><span class="rule-id">${r.id}</span><span class="rule-val">${r.strength.toFixed(2)}</span></div>
      <p>JIKA kesegaran <b>${labelOf(r.if)}</b> MAKA diskon <b>${labelOf(r.then)}</b></p>
      <div class="bar"><i style="width:${r.strength * 100}%"></i></div>`;
    rules.append(d);
  });

  $("#legendOut").innerHTML = state.cfg.output_sets.map((s) =>
    `<span><i class="sw" style="background:${COLOR_OUT[s.key]}"></i>${s.label} (dipotong di ${res.clip[s.key].toFixed(2)})</span>`).join("");

  const rotten = detection && !detection.sellable;
  $("#notForSale").classList.toggle("hide", !rotten);
  $("#resultBox").classList.toggle("hide", !!rotten);
  if (rotten) return;

  const price = Number(el.price.value) || 0;
  $("#discount").textContent = pct(res.discount);
  $("#initial").textContent = rupiah(price);
  $("#final").textContent = rupiah(price * (1 - res.discount / 100));
  $("#vsFuzzy").textContent = pct(res.discount) + "%";
  $("#vsFixed").textContent = pct(res.fixed_discount) + "%";
  $("#barFuzzy").style.width = (res.discount / state.cfg.out_max) * 100 + "%";
  $("#barFixed").style.width = (res.fixed_discount / state.cfg.out_max) * 100 + "%";

  const delta = res.discount - res.fixed_discount;
  let note = `Kelas dominan: <b>${res.dominant_label}</b>. `;
  if (res.min_discount_applied) note += `Centroid ${pct(res.centroid)}% di bawah ambang ${state.cfg.min_discount}%, sehingga diskon ditetapkan 0%. `;
  note += Math.abs(delta) < 0.5
    ? "Pada titik ini fuzzy hampir sama dengan skema tetap."
    : `Fuzzy <b>${delta > 0 ? "+" : "−"}${pct(Math.abs(delta))} poin</b> ${delta > 0 ? "lebih tinggi" : "lebih rendah"} daripada skema tetap karena mempertimbangkan derajat keanggotaan, bukan hanya kelasnya.`;
  $("#vsNote").innerHTML = note;
}

async function runFuzzy() {
  if (!state.cfg) return;
  const mine = ++state.seq;
  const price = Number(el.price.value) > 0 ? Number(el.price.value) : 20000;
  try {
    const res = await getJSON(`/api/fuzzy?score=${el.score.value}&price=${price}`);
    if (mine !== state.seq) return;      // abaikan respons usang
    const det = state.detections.find((d) => d.id === state.selected);
    renderLab(res, det);
  } catch (e) { setMsg(e.message, true); }
}
function scheduleFuzzy() { clearTimeout(state.timer); state.timer = setTimeout(runFuzzy, 40); }

el.score.addEventListener("input", () => {
  el.scoreOut.textContent = el.score.value;
  if (state.selected !== null) { state.selected = null; markSelection(); }
  $("#labSourceText").textContent = "Simulasi manual";
  scheduleFuzzy();
});
el.price.addEventListener("input", scheduleFuzzy);

/* ---------- daftar apel ---------- */
function markSelection() {
  document.querySelectorAll(".item").forEach((n) => n.classList.toggle("active", Number(n.dataset.id) === state.selected));
  document.querySelectorAll(".chip").forEach((n) => n.classList.toggle("active", (n.dataset.id === "manual" ? state.selected === null : Number(n.dataset.id) === state.selected)));
}
function selectDetection(id) {
  const d = state.detections.find((x) => x.id === id);
  if (!d) return;
  state.selected = id;
  const sc = Math.round(d.freshness.score);
  el.score.value = sc; el.scoreOut.textContent = sc;
  const src = { yolo: "Kelas YOLO", manual: "Input simulasi" }[d.freshness.source];
  $("#labSourceText").textContent = `${src} · apel #${id}`;
  markSelection();
  runFuzzy();
}
function selectManual() {
  state.selected = null;
  $("#labSourceText").textContent = "Simulasi manual";
  markSelection(); runFuzzy();
}

function renderDetections(data) {
  state.detections = data.detections;
  const list = $("#items"), chips = $("#chips");
  list.innerHTML = ""; chips.innerHTML = "";
  if (!data.detections.length) {
    list.textContent = "YOLO tidak menemukan apel/buah pada gambar ini.";
    chips.classList.add("hide");
    return;
  }
  data.detections.forEach((d) => {
    const fr = d.freshness;
    const cls = fr.label ? ID[fr.label] : "Simulasi";
    const conf = fr.confidence != null ? ` · ${(fr.confidence * 100).toFixed(0)}%` : "";
    const b = document.createElement("button");
    b.type = "button"; b.className = "item"; b.dataset.id = d.id;
    let tag = `<span class="tag off">Tidak dijual</span>`;
    if (d.sellable) tag = d.fuzzy.discount > 0 ? `<span class="tag warn">−${pct(d.fuzzy.discount)}%</span>` : `<span class="tag">Tanpa diskon</span>`;
    else tag = `<span class="tag bad">Tidak dijual</span>`;
    b.innerHTML = `<span class="no">${d.id}</span><span class="nm">${d.object} · YOLO ${(d.confidence * 100).toFixed(0)}%<small>Skor ${fr.score.toFixed(1)} · ${cls}${conf}</small></span>${tag}`;
    b.addEventListener("click", () => { selectDetection(d.id); document.getElementById("fuzzy").scrollIntoView({ behavior: "smooth" }); });
    list.append(b);

    const c = document.createElement("button");
    c.type = "button"; c.className = "chip"; c.dataset.id = d.id; c.textContent = `Apel #${d.id} · ${cls}`;
    c.addEventListener("click", () => selectDetection(d.id));
    chips.append(c);
  });
  const m = document.createElement("button");
  m.type = "button"; m.className = "chip chip-manual"; m.dataset.id = "manual"; m.textContent = "Simulasi bebas";
  m.addEventListener("click", selectManual);
  chips.append(m);
  chips.classList.remove("hide");
}

/* ---------- submit ---------- */
el.form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!el.image.files.length) { setMsg("Pilih gambar terlebih dahulu.", true); return; }
  const fd = new FormData(el.form);
  fd.set("freshness", el.score.value);
  el.submit.disabled = true; el.submit.textContent = "Sedang memproses…";
  setMsg("Backend menjalankan YOLO, penilaian kesegaran, dan Fuzzy Mamdani…");
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const d = await res.json();
    if (!res.ok) throw new Error(d.error || "Gagal memproses gambar.");
    $("#empty").classList.add("hide"); $("#results").classList.remove("hide");
    $("#resultImage").src = d.result_image + "?t=" + Date.now();
    $("#count").textContent = d.detected_count;
    $("#sellable").textContent = d.sellable_count;
    $("#rotten").textContent = d.rotten_count;
    $("#avg").textContent = d.avg_discount == null ? "—" : pct(d.avg_discount) + "%";
    $("#noticeLi").textContent = d.notice; $("#noticeLi").classList.remove("hide");
    renderDetections(d);
    const first = d.detections.find((x) => x.sellable) || d.detections[0];
    if (first) selectDetection(first.id);
    setMsg(`Analisis selesai · perangkat: ${d.device}`);
    loadStatus();
  } catch (err) { setMsg(err.message, true); }
  finally { el.submit.disabled = false; el.submit.innerHTML = 'Jalankan analisis <span aria-hidden="true">→</span>'; }
});

/* ---------- inisialisasi ---------- */
async function loadStatus() {
  try {
    const d = await getJSON("/api/status");
    $("#yolo").textContent = d.yolo; $("#fuzzyStatus").textContent = d.fuzzy;
  } catch { $("#yolo").textContent = "Backend belum terhubung"; }
}
async function init() {
  loadStatus();
  try {
    state.cfg = await getJSON("/api/fuzzy/config");
    $("#minDisc").textContent = state.cfg.min_discount;
    runFuzzy();
  } catch (e) { setMsg("Fuzzy Lab gagal dimuat: " + e.message, true); }
}
init();
