// Ortak arayüz kodu: API, ayar formu, grafik çizimi. (dış bağımlılık yok, çevrimdışı çalışır)
"use strict";

const TOKEN = new URLSearchParams(location.search).get("token") || "";

async function api(path, body) {
  const opt = { headers: { "X-Token": TOKEN } };
  if (body !== undefined) {
    opt.method = "POST";
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}

// ---------------------------------------------------------------- biçimlendirme
const fmt = {
  num(n) {
    if (n == null) return "–";
    const a = Math.abs(n);
    if (a >= 1e6) return (n / 1e6).toFixed(2) + "M";
    if (a >= 1e4) return (n / 1e3).toFixed(1) + "K";
    return Math.round(n).toLocaleString("tr-TR");
  },
  dur(s) {
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    return h ? `${h}sa ${m}dk` : `${m}dk ${s % 60}sn`;
  },
  val(v) {
    if (typeof v !== "number") return String(v);
    if (Number.isInteger(v)) return v.toLocaleString("tr-TR");
    if (Math.abs(v) < 0.01 && v !== 0) return v.toExponential(1);
    return +v.toFixed(4) + "";
  },
};

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
}

function toast(msg, bad = false) {
  let t = document.getElementById("toast");
  if (!t) { t = el("div", { id: "toast" }); document.body.append(t); }
  t.textContent = msg;
  t.className = "show" + (bad ? " bad" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = ""), 2600);
}

// ---------------------------------------------------------------- mod / kontrol
async function setMode(m) {
  try { await api("/api/control", { cmd: m }); poll(); }
  catch (e) { toast(e.message, true); }
}
async function saveModel(name) {
  try { const r = await api("/api/control", { cmd: "save", name }); toast("Kaydedildi: " + r.file); refreshModels(); }
  catch (e) { toast(e.message, true); }
}
async function loadModel(name) {
  if (!confirm(`'${name}' yüklensin mi? Mevcut model kaydedilmediyse kaybolur.`)) return;
  try { await api("/api/control", { cmd: "load", name }); toast("Yüklendi: " + name); poll(); }
  catch (e) { toast(e.message, true); }
}
async function newModel() {
  if (!confirm("Yeni model oluşturulsun mu? Mevcut model kaydedilmediyse kaybolur.")) return;
  try { await api("/api/control", { cmd: "new_model" }); toast("Yeni model: oyundan ilk gözlem gelince kurulacak"); poll(); }
  catch (e) { toast(e.message, true); }
}

// ---------------------------------------------------------------- model silme / beyin profilleri
async function deleteModel(name) {
  if (!confirm("'" + name + "' silinsin mi? Bu işlem geri alınamaz.")) return;
  try {
    await api("/api/control", { cmd: "delete_model", name });
    toast("Silindi: " + name);
    refreshModels(); poll();
  } catch (e) { toast(e.message, true); }
}
async function saveProfile(mode, name) {
  try {
    await api("/api/control", { cmd: "save_profile", mode });
    toast(name + " beyini kaydedildi");
    poll();
  } catch (e) { toast(e.message, true); }
}
async function loadProfile(mode, name) {
  if (!confirm(name + " beyin profili yüklensin mi?")) return;
  try {
    await api("/api/control", { cmd: "load_profile", mode });
    toast(name + " beyini yüklendi");
    poll();
  } catch (e) { toast(e.message, true); }
}
async function deleteProfile(mode, name) {
  if (!confirm(name + " beyin profili silinsin mi?")) return;
  try {
    await api("/api/control", { cmd: "delete_profile", mode });
    toast(name + " profili silindi");
    poll();
  } catch (e) { toast(e.message, true); }
}

// ---------------------------------------------------------------- ayar formu
let SCHEMA = [];
const cfgInputs = {};          // key -> {set(v)}
const pendingCfg = {};
let cfgTimer = null;

function queueCfg(key, value) {
  pendingCfg[key] = value;
  clearTimeout(cfgTimer);
  cfgTimer = setTimeout(async () => {
    const body = { ...pendingCfg };
    for (const k in pendingCfg) delete pendingCfg[k];
    try {
      const r = await api("/api/config", body);
      if (r.restart && r.restart.length) toast("Kaydedildi — 'Yeni model' ile geçerli olur", false);
      else toast("Uygulandı ✓");
    } catch (e) { toast(e.message, true); }
  }, 350);
}

function stepDecimals(step) {
  const s = String(step);
  return s.includes("e-") ? +s.split("e-")[1] : (s.split(".")[1] || "").length;
}

function buildField(s, cfg, opts) {
  const v = cfg[s.key];
  const isBool = s.type === "bool";
  const row = el("div", { class: "field" + (isBool ? " boolfield" : "") + (s.live ? "" : " restart"), "data-key": s.key });
  const label = el("label", {}, s.label, s.live ? null : el("span", { class: "tag", title: "Yeni model gerektirir" }, "yeni model"));
  row.append(label);
  let ctl;
  if (isBool) {
    const cb = el("input", { type: "checkbox", class: "switch" });
    cb.checked = !!v;
    cb.addEventListener("change", () => queueCfg(s.key, cb.checked));
    ctl = cb;
    cfgInputs[s.key] = { set: (x) => { if (document.activeElement !== cb) cb.checked = !!x; } };
  } else if (s.type === "choice") {
    const sel = el("select", {}, s.choices.map((c) => el("option", { value: c }, String(c).toUpperCase())));
    sel.value = String(v);
    sel.addEventListener("change", () => queueCfg(s.key, sel.value));
    ctl = sel;
    cfgInputs[s.key] = { set: (x) => { if (document.activeElement !== sel) sel.value = String(x); } };
  } else {
    const dec = stepDecimals(s.step || 1);
    const num = el("input", { type: "number", min: s.min, max: s.max, step: s.step || "any", inputmode: "decimal" });
    num.value = v;
    const toRange = (x) => s.log ? Math.log10(x) : x;
    const fromRange = (x) => s.log ? +Math.pow(10, x).toPrecision(2) : +(+x).toFixed(dec);
    const rng = el("input", {
      type: "range", min: toRange(s.min), max: toRange(s.max),
      step: s.log ? 0.01 : (s.step || "any"),
    });
    rng.value = toRange(v);
    rng.addEventListener("input", () => { num.value = fromRange(rng.value); });
    rng.addEventListener("change", () => queueCfg(s.key, +num.value));
    num.addEventListener("change", () => { rng.value = toRange(+num.value); queueCfg(s.key, +num.value); });
    const wrap = el("div", { class: "numwrap" });
    if (opts.steppers) {
      const bump = (dir) => {
        let x = +num.value;
        x = s.log ? x * (dir > 0 ? 1.25 : 0.8) : x + dir * (s.step || 1);
        x = Math.min(s.max, Math.max(s.min, x));
        num.value = s.log ? +x.toPrecision(2) : +x.toFixed(dec);
        rng.value = toRange(+num.value);
        queueCfg(s.key, +num.value);
      };
      wrap.append(el("button", { class: "step", type: "button", onclick: () => bump(-1) }, "−"), num,
                  el("button", { class: "step", type: "button", onclick: () => bump(1) }, "+"));
    } else wrap.append(num);
    ctl = el("div", { class: "numctl" }, rng, wrap);
    cfgInputs[s.key] = {
      set: (x) => {
        if (document.activeElement === num || document.activeElement === rng) return;
        num.value = x; rng.value = toRange(x);
      },
    };
  }
  row.append(ctl);
  if (s.help) {
    // telefonda yardim metni katlanir: liste cok uzun olmasin
    if (opts.foldHelp) {
      const box = el("details", { class: "helpbox" }, el("summary", {}, "Bilgi"));
      box.append(el("div", { class: "help" }, s.help));
      row.append(box);
    } else {
      row.append(el("div", { class: "help" }, s.help));
    }
  }
  return row;
}

function buildSettings(container, cfg, opts = {}) {
  container.innerHTML = "";
  const groups = {};
  for (const s of SCHEMA) (groups[s.group] ||= []).push(s);
  const order = opts.order || Object.keys(groups);
  for (const g of order) {
    if (!groups[g]) continue;
    const det = el("details", { class: "group", open: opts.openAll || g === order[0] || null });
    det.append(el("summary", {}, g, el("span", { class: "count" }, groups[g].length)));
    const body = el("div", { class: "gbody" });
    for (const s of groups[g]) body.append(buildField(s, cfg, opts));
    det.append(body);
    container.append(det);
  }
  container.append(el("button", {
    class: "btn ghost small", type: "button",
    onclick: async () => {
      if (!confirm("Tüm ayarlar varsayılana dönsün mü?")) return;
      await api("/api/control", { cmd: "reset_defaults" }); toast("Varsayılanlar yüklendi"); syncSettings(true);
    },
  }, "Varsayılanlara dön"));
}

async function syncSettings(force) {
  const st = await api("/api/state");
  for (const [k, inp] of Object.entries(cfgInputs)) if (k in st.cfg) inp.set(st.cfg[k]);
}

// ---------------------------------------------------------------- grafikler
function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function prepCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function axisFmt(v) {
  const a = Math.abs(v);
  if (a < 1e-12) return "0";
  if (a >= 1e4) return fmt.num(v);
  if (a < 0.01) return v.toExponential(1).replace("e-", "e-");
  return String(+v.toPrecision(3));
}

function niceRange(lo, hi) {
  if (!isFinite(lo) || !isFinite(hi)) return [0, 1];
  if (lo === hi) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

// series: [{data:[], color, width, dots}]
function drawLine(cv, series, opt = {}) {
  const { ctx, w, h } = prepCanvas(cv);
  const L = 46, R = 8, T = 8, B = 18;
  const all = series.flatMap((s) => s.data).filter((x) => isFinite(x));
  const muted = css("--muted"), grid = css("--grid");
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  if (!all.length) {
    ctx.fillStyle = muted; ctx.textAlign = "center";
    ctx.fillText(opt.empty || "Veri bekleniyor…", w / 2, h / 2);
    return;
  }
  let [lo, hi] = niceRange(opt.min ?? Math.min(...all), opt.max ?? Math.max(...all));
  if (opt.min != null) lo = opt.min;
  if (opt.max != null) hi = opt.max;
  const X = (i, n) => L + (n <= 1 ? 0 : (i / (n - 1)) * (w - L - R));
  const Y = (v) => T + (1 - (v - lo) / (hi - lo)) * (h - T - B);
  ctx.strokeStyle = grid; ctx.lineWidth = 1; ctx.fillStyle = muted; ctx.textAlign = "right";
  for (let k = 0; k <= 3; k++) {
    const v = lo + ((hi - lo) * k) / 3, y = Y(v);
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
    ctx.fillText(axisFmt(v), L - 5, y + 4);
  }
  for (const s of series) {
    const n = s.data.length;
    if (s.dots) {
      ctx.fillStyle = s.color;
      ctx.globalAlpha = 0.35;
      s.data.forEach((v, i) => { if (isFinite(v)) ctx.fillRect(X(i, n) - 1, Y(v) - 1, 2, 2); });
      ctx.globalAlpha = 1;
      continue;
    }
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.lineJoin = "round";
    ctx.beginPath();
    s.data.forEach((v, i) => { const x = X(i, n), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
    if (s.fill) {
      ctx.lineTo(X(n - 1, n), Y(lo)); ctx.lineTo(X(0, n), Y(lo)); ctx.closePath();
      ctx.globalAlpha = 0.12; ctx.fillStyle = s.color; ctx.fill(); ctx.globalAlpha = 1;
    }
  }
  if (opt.xlabel) {
    ctx.fillStyle = muted; ctx.textAlign = "right";
    ctx.fillText(opt.xlabel, w - R, h - 4);
  }
}

// Ölüm haritası: bölümün her %1'inde kaç kez ölündü
function drawDeaths(cv, deaths, best) {
  const { ctx, w, h } = prepCanvas(cv);
  const L = 8, R = 8, T = 6, B = 18;
  const muted = css("--muted"), accent = css("--danger"), good = css("--accent");
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  const max = Math.max(1, ...(deaths || [0]));
  const bw = (w - L - R) / 100;
  ctx.fillStyle = css("--grid");
  ctx.fillRect(L, h - B, w - L - R, 1);
  if (best != null) {
    ctx.fillStyle = good; ctx.globalAlpha = 0.15;
    ctx.fillRect(L, T, (best / 100) * (w - L - R), h - T - B);
    ctx.globalAlpha = 1;
  }
  (deaths || []).forEach((d, i) => {
    if (!d) return;
    const bh = Math.max(2, Math.sqrt(d / max) * (h - T - B));
    ctx.fillStyle = accent;
    ctx.globalAlpha = 0.45 + 0.55 * (d / max);
    ctx.fillRect(L + i * bw + 0.5, h - B - bh, Math.max(1, bw - 1), bh);
  });
  ctx.globalAlpha = 1;
  ctx.fillStyle = muted;
  for (const p of [0, 25, 50, 75, 100]) {
    ctx.textAlign = p === 0 ? "left" : p === 100 ? "right" : "center";
    ctx.fillText(p + "%", L + (p / 100) * (w - L - R), h - 4);
  }
}

// ---------------------------------------------------------------- canlı görüntü
// Botun gördüğü ızgara: satır 0 = en alt. Oyuncu x=0 (sütun 4), y=0 (satır 12).
const VIEW_BITS = [
  // [bit, renk değişkeni, etiket] — öncelik sırası: üstteki baskın
  [1, "--danger", "diken"], [7, "#c77dff", "dash orb"], [2, "--warn", "orb"], [3, "#ff7ac6", "pad"],
  [4, "--accent2", "portal"], [0, "#9aa6bd", "blok"], [5, "#7c8aa5", "eğim"], [6, "#2b3346", "zemin"],
];
function viewColor(bits) {
  for (const [b, c] of VIEW_BITS) if (bits & (1 << b)) return c.startsWith("--") ? css(c) : c;
  return null;
}
function drawView(cv, v) {
  const { ctx, w, h } = prepCanvas(cv);
  if (!v || v.none) {
    ctx.fillStyle = css("--muted"); ctx.font = "12px system-ui"; ctx.textAlign = "center";
    ctx.fillText("Oyun bağlanınca botun gördüğü alan burada görünecek", w / 2, h / 2);
    return;
  }
  const cs = Math.min(w / v.gw, h / v.gh);
  const ox = (w - cs * v.gw) / 2, oy = (h - cs * v.gh) / 2;
  ctx.fillStyle = "#0a0d12"; ctx.fillRect(ox, oy, cs * v.gw, cs * v.gh);
  for (let r = 0; r < v.gh; r++) {
    for (let c = 0; c < v.gw; c++) {
      const bits = v.grid[r * v.gw + c];
      if (!bits) continue;
      ctx.fillStyle = viewColor(bits);
      ctx.fillRect(ox + c * cs + 0.5, oy + (v.gh - 1 - r) * cs + 0.5, cs - 1, cs - 1);
    }
  }
  // oyuncu (30x30 birim = 2x2 hücre, merkez x=0,y=0)
  const pc = 4, pr = 12;
  ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2;
  ctx.strokeRect(ox + (pc - 1) * cs, oy + (v.gh - pr - 1) * cs, cs * 2, cs * 2);
  if (v.a) { ctx.fillStyle = css("--accent"); ctx.globalAlpha = 0.35; ctx.fillRect(ox + (pc - 1) * cs, oy + (v.gh - pr - 1) * cs, cs * 2, cs * 2); ctx.globalAlpha = 1; }
}
function viewLegend() {
  return VIEW_BITS.map(([b, c, l]) => `<span><i style="background:${c.startsWith("--") ? `var(${c})` : c}"></i>${l}</span>`).join("");
}
function viewInfo(v) {
  if (!v || v.none) return "–";
  const bar = `<span class="pbar"><i style="width:${Math.round(v.p1 * 100)}%"></i></span>`;
  return `<b class="${v.a ? "bas" : ""}">${v.a ? "BAS" : "bırak"}</b> ${bar} p=${v.p1.toFixed(2)} · ${v.mode}` +
    `${v.upside ? " · ters" : ""}${v.on_ground ? " · yerde" : ""} · %${v.pct.toFixed(1)} · ${v.local ? "oyun içi karar" : "trainer kararı"}`;
}
let viewEnv = null, viewTimer = null;
function startView(cv, infoEl, selEl, isVisible) {
  clearInterval(viewTimer);
  viewTimer = setInterval(async () => {
    if (isVisible && !isVisible()) return;
    const v = await api("/api/view" + (viewEnv ? "?env=" + viewEnv : "")).catch(() => null);
    drawView(cv, v);
    infoEl.innerHTML = viewInfo(v);
    if (selEl && v && v.envs) {
      const key = v.envs.join(",");
      if (selEl.dataset.k !== key) {
        selEl.dataset.k = key;
        selEl.innerHTML = v.envs.map((e) => `<option value="${e}">Oyun #${e}</option>`).join("");
        selEl.style.display = v.envs.length > 1 ? "" : "none";
      }
      if (!viewEnv) selEl.value = String(v.env);
    }
  }, 250);
  if (selEl) selEl.onchange = () => { viewEnv = selEl.value; };
}

// ---------------------------------------------------------------- env kartları / log
function envCard(e) {
  const statusCls = { "eğitim": "ok", "değerlendirme": "info", "duraklatıldı": "warn" }[e.status] || "warn";
  return el("div", { class: "env" },
    el("div", { class: "env-head" },
      el("b", {}, "#" + e.id + " · " + e.platform),
      e.local ? el("span", { class: "pill info", title: "Karar oyunun içinde veriliyor" }, `yerel v${e.weights_ver}`) : null,
      el("span", { class: "pill " + statusCls }, e.status)),
    el("div", { class: "env-level", title: e.level }, e.level),
    el("div", { class: "bar" },
      el("i", { style: `width:${Math.min(100, e.best_pct)}%`, class: "best" }),
      el("i", { style: `width:${Math.min(100, e.pct)}%`, class: "cur" })),
    el("div", { class: "env-stats" },
      el("span", {}, `%${e.pct.toFixed(1)}`),
      el("span", {}, `rekor %${e.best_pct.toFixed(1)}`),
      el("span", {}, `${e.sps.toFixed(0)} adım/s`),
      el("span", {}, `${e.episodes} bölüm`),
      el("span", {}, `${e.cp_count} cp`)),
    e.target_fps ? el("div", { class: "env-perf" },
      el("span", { class: e.fps >= e.target_fps * 0.95 ? "good" : (e.fps >= e.target_fps * 0.85 ? "mid" : "bad") },
        `FPS ${e.fps.toFixed(0)}/${e.target_fps.toFixed(0)}`),
      el("span", {}, `aralık ${e.cur_repeat}`),
      el("span", {}, `hız ${e.cur_ts}x`),
      el("span", {}, `trainer %${Math.round(e.trainer_load * 100)}`),
      e.tune_phase && e.tune_phase !== "kapalı"
        ? el("div", { class: "tune" }, `otomatik: ${e.tune_phase}${e.tune_reason ? " — " + e.tune_reason : ""}`) : null) : null);
}

// Her oyun modunun beyin durumu (per-mode beyinler acikken)
function renderModeBrains(container, modes, opts = {}) {
  container.innerHTML = "";
  if (!modes || !modes.length) {
    container.append(el("div", { class: "empty" }, "Henüz mod beyini yok."));
    return;
  }
  // telefonda tablo yerine kart listesi (7 sutun telefona sigmaz)
  if (opts.cards) {
    const box = el("div", { class: "braincards" });
    for (const m of modes) {
      box.append(el("div", { class: "braincard" + (m.active ? "" : " off") },
        el("div", { class: "bc-head" }, el("b", {}, m.name),
          el("span", { class: "pill " + (m.active ? "ok" : "warn") }, m.active ? "aktif" : "bekliyor")),
        el("div", { class: "bc-stats" },
          el("span", {}, "adım " + fmt.num(m.steps)),
          el("span", {}, "günc. " + fmt.num(m.updates)),
          el("span", {}, "bölüm " + fmt.num(m.episodes)),
          el("span", {}, m.episodes ? "ort %" + m.avg_pct.toFixed(1) : "ort %–"),
          m.eps != null ? el("span", {}, "ε " + m.eps.toFixed(2)) : null),
        el("div", { class: "bc-acts" },
          el("button", { class: "btn small", type: "button", onclick: () => saveProfile(m.mode, m.name) }, "Kaydet"),
          el("button", { class: "btn small", type: "button", onclick: () => loadProfile(m.mode, m.name) }, "Yükle"),
          m.profile_exists
            ? el("button", { class: "btn small danger", type: "button", onclick: () => deleteProfile(m.mode, m.name) }, "Sil")
            : null),
        m.profile_exists ? el("div", { class: "hint", style: "margin-top:7px" }, "Profil kayıtlı: " + m.profile_time) : null));
    }
    container.append(box);
    return;
  }
  const hasEps = modes.some((m) => m.eps != null);
  const rows = modes.map((m) => {
    const live = m.active ? "on" : "off";
    return el("tr", { class: live },
      el("td", { class: "mn" }, m.name),
      el("td", {}, fmt.num(m.steps)),
      el("td", {}, fmt.num(m.updates)),
      el("td", {}, fmt.num(m.episodes)),
      el("td", {}, m.episodes ? m.avg_pct.toFixed(1) + "%" : "-"),
      hasEps ? el("td", {}, m.eps != null ? m.eps.toFixed(2) : "-") : null,
      el("td", { class: "acts" },
        el("button", { class: "btn small", type: "button", onclick: () => saveProfile(m.mode, m.name) }, "Kaydet"),
        el("button", { class: "btn small", type: "button", onclick: () => loadProfile(m.mode, m.name) }, "Yükle"),
        m.profile_exists
          ? el("button", { class: "btn small danger", type: "button", onclick: () => deleteProfile(m.mode, m.name) }, "Sil")
          : null,
        m.profile_exists ? el("small", {}, m.profile_time) : null));
  });
  container.append(el("table", { class: "mtable" },
    el("thead", {}, el("tr", {},
      el("th", {}, "Mod"), el("th", {}, "Adim"), el("th", {}, "Guncelleme"),
      el("th", {}, "Bolum"), el("th", {}, "Ort %"), hasEps ? el("th", {}, "e") : null,
      el("th", {}, "Beyin profili"))),
    el("tbody", {}, ...rows)));
}

function renderEnvs(container, envs) {
  container.innerHTML = "";
  if (!envs.length) {
    container.append(el("div", { class: "empty" },
      "Bağlı oyun yok. GD'de modu açıp bir bölüme gir (mod ayarlarında Trainer IP doğru olmalı)."));
    return;
  }
  envs.forEach((e) => container.append(envCard(e)));
}

function renderLogs(container, logs) {
  const atBottom = container.scrollHeight - container.scrollTop - container.clientHeight < 30;
  container.textContent = logs.join("\n");
  if (atBottom) container.scrollTop = container.scrollHeight;
}

async function refreshModels(container) {
  container = container || document.getElementById("models");
  if (!container) return;
  const list = await api("/api/models").catch(() => []);
  container.innerHTML = "";
  if (!list.length) container.append(el("div", { class: "empty" }, "Kayıtlı model yok"));
  for (const m of list) {
    container.append(el("div", { class: "model" },
      el("div", {}, el("b", {}, m.name), el("small", {}, m.size_mb + " MB · " + m.time)),
      el("div", { class: "acts" },
        el("button", { class: "btn small", type: "button", onclick: () => loadModel(m.name) }, "Yükle"),
        el("button", { class: "btn small danger", type: "button", onclick: () => deleteModel(m.name) }, "Sil"))));
  }
}

// ---------------------------------------------------------------- yoklama döngüsü
let onState = () => {};
let lastState = null;
async function poll() {
  try {
    const st = await api("/api/state");
    lastState = st;
    document.body.classList.remove("offline");
    onState(st);
  } catch (e) {
    document.body.classList.add("offline");
  }
}

async function boot(handler, interval = 1000) {
  onState = handler;
  try { SCHEMA = await api("/api/schema"); } catch (e) { toast("Trainer'a ulaşılamadı", true); }
  await poll();
  setInterval(poll, interval);
  window.addEventListener("resize", () => lastState && onState(lastState));
}
