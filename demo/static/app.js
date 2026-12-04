"use strict";
/* CountGuard demo UI. Vanilla JS, no dependencies, works offline. */

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const fmtInt = (x) => Math.round(x).toLocaleString("en-US");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function pct(x, d = 1) {
  if (x == null || isNaN(x)) return "–";
  if (x === 0) return "0%";
  const v = 100 * x;
  if (Math.abs(v) < 0.1) return (v < 0 ? "−" : "") + "<0.1%";
  return v.toFixed(Math.abs(v) >= 10 ? (d > 1 ? 1 : 0) : d).replace("-", "−") + "%";
}
async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}
function seg(id, onChange) {
  const el = document.getElementById(id);
  el.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.classList.contains("on")) return;
    $$("button", el).forEach((x) => x.classList.toggle("on", x === b));
    onChange && onChange(b.dataset.v);
  });
  return {
    get: () => $("button.on", el)?.dataset.v,
    set: (v) => $$("button", el).forEach((x) => x.classList.toggle("on", x.dataset.v === String(v))),
    el,
  };
}

/* ------------------------------------------------------------------ nav */
const redrawers = [];
function redrawAll() { redrawers.forEach((f) => f()); }
window.addEventListener("resize", () => { clearTimeout(window._rz); window._rz = setTimeout(redrawAll, 120); });

const STEP_INIT = {};

/* ================================================================== frontier chart */
const FAM = {
  suppression: { name: "Suppression", color: "--f-thr", shape: "square" },
  rounding: { name: "Suppression + rounding", color: "--f-rnd", shape: "circle" },
  generalization: { name: "Generalization", slabel: "Generalization: coarser to the right", color: "--f-gen", shape: "diamond" },
  dp: { name: "Differential privacy", color: "--f-dp", shape: "triangle" },
};
const FRONT = {};
async function frontierData(n) {
  if (!FRONT[n]) FRONT[n] = await getJSON(`/api/frontier?n=${n}`);
  return FRONT[n];
}
function shortLabel(p) {
  if (p.group === "rounding") return `round ${p.params.base}`;
  return p.label;
}
/* slider ticks: the slider's own label already names the family */
function tickLabel(p) {
  if (p.group === "generalization") return p.params.short || p.label;
  return shortLabel(p).replace(/^DP /, "");
}
function clusterLabel(list) {
  if (list.length === 1) return shortLabel(list[0]);
  const by = {};
  for (const p of list) (by[p.group] ||= []).push(p);
  const out = [];
  if (by.suppression) out.push("k=" + by.suppression.map((p) => p.params.k).join(", "));
  if (by.rounding) out.push("round " + by.rounding.map((p) => p.params.base).join(", "));
  if (by.generalization) out.push(by.generalization.map(shortLabel).join(" · "));
  if (by.dp) out.push("DP ρ=" + by.dp.map((p) => p.params.rho).join(", "));
  return out.join(" · ");
}

function marker(shape, x, y, r, fill, cls = "mk") {
  const s = `fill="${fill}" class="${cls}"`;
  if (shape === "circle") return `<circle cx="${x}" cy="${y}" r="${r}" ${s}/>`;
  if (shape === "square") return `<rect x="${x - r * 0.9}" y="${y - r * 0.9}" width="${r * 1.8}" height="${r * 1.8}" rx="2" ${s}/>`;
  if (shape === "diamond") return `<path d="M${x} ${y - r * 1.25}L${x + r * 1.25} ${y}L${x} ${y + r * 1.25}L${x - r * 1.25} ${y}Z" ${s}/>`;
  const tri = `M${x} ${y - r * 1.25}L${x + r * 1.15} ${y + r * 0.85}L${x - r * 1.15} ${y + r * 0.85}Z`;
  if (shape === "triangle-open") return `<path d="${tri}" fill="var(--surface)" stroke="${fill}" stroke-width="2.5" class="${cls}"/>`;
  return `<path d="${tri}" ${s}/>`;
}
function mkSwatch(f) {
  const c = css(FAM[f].color);
  return `<svg class="mkr" viewBox="-7 -7 14 14">${marker(FAM[f].shape, 0, 0, 5, c, "")}</svg>`;
}

/* shop (build-your-own mode): { you, trail: [...], ghosts: [...], onGhost } drawn instead of the
   presets; the presets still set the axes, so they stay put while you shop */
function drawFrontier(svg, data, { sel = null, onSelect = null, compact = false, shop = null } = {}) {
  const W = svg.clientWidth || 900, H = svg.clientHeight || 600;
  const m = { l: 64, r: 18, t: 16, b: 52 };
  const pts = data.points;
  const ov = shop ? [...shop.trail, ...shop.ghosts, shop.you].filter(Boolean) : [];
  const maxL = Math.max(0.12, ...pts.map((p) => p.loss), ...ov.map((p) => p.loss)) * 1.04;
  const maxR = Math.max(0.06, ...pts.map((p) => p.risk), ...ov.map((p) => p.risk)) * 1.06;
  const sx = (v) => m.l + (Math.sqrt(Math.max(0, v)) / Math.sqrt(maxL)) * (W - m.l - m.r);
  const sy = (v) => H - m.b - (Math.sqrt(Math.max(0, v)) / Math.sqrt(maxR)) * (H - m.t - m.b);
  const xt = [0, 0.01, 0.05, 0.1, 0.25, 0.5, 1].filter((v) => v <= maxL);
  const yt = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5].filter((v) => v <= maxR);
  let h = "";
  for (const v of xt) h += `<line class="grid" x1="${sx(v)}" x2="${sx(v)}" y1="${m.t}" y2="${H - m.b}"/><text class="tick" x="${sx(v)}" y="${H - m.b + 18}" text-anchor="middle">${pct(v, 0)}</text>`;
  for (const v of yt) h += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${sy(v)}" y2="${sy(v)}"/><text class="tick" x="${m.l - 8}" y="${sy(v) + 4}" text-anchor="end">${pct(v, 0)}</text>`;
  h += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  h += `<text class="axt" x="${(m.l + W - m.r) / 2}" y="${H - 10}" text-anchor="middle">Accuracy loss</text>`;
  h += `<text class="axt" transform="translate(16 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle">Re-identification risk</text>`;
  const bx = sx(data.targets.loss), by = sy(data.targets.risk);
  h += `<rect class="boxr" x="${m.l}" y="${by}" width="${bx - m.l}" height="${H - m.b - by}"/>`;
  // Pareto staircase
  const pp = pts.map((p) => ({ p, r: p.risk, l: p.loss }));
  const par = pp.filter((a) => !pp.some((b) => b !== a && b.r <= a.r && b.l <= a.l && (b.r < a.r || b.l < a.l))).sort((a, b) => a.l - b.l);
  if (par.length > 1 && !shop) {
    let d = `M${sx(par[0].l)} ${sy(par[0].r)}`;
    for (let i = 1; i < par.length; i++) d += `H${sx(par[i].l)}V${sy(par[i].r)}`;
    h += `<path class="pareto" d="${d}"/>`;
  }
  // markers
  const placed = [{ x: m.l, y: by - 22, w: 330, h: 20 }];  // keep the target-box caption clear
  const R = compact ? 6 : 7;
  for (const p of [...pts, ...ov]) {
    const x = sx(p.loss), y = sy(p.risk);
    p._x = x; p._y = y;
    if (!shop || ov.includes(p)) placed.push({ x: x - R - 2, y: y - R - 2, w: 2 * R + 4, h: 2 * R + 4 });
  }
  // labels: one per cluster of coincident points, greedy placement, leader line when pushed away
  let lab = "";
  const cl = new Map();
  for (const p of pts) { const key = `${Math.round(p._x / 7)}_${Math.round(p._y / 7)}`; (cl.get(key) || cl.set(key, []).get(key)).push(p); }
  const reps = [...cl.values()].map((list) => Object.assign(Object.create(list[0]), { _text: clusterLabel(list), _sel: list.some((q) => q.id === sel) }));
  let order = reps.sort((a, b) => (b._sel - a._sel) || (b.pareto - a.pareto) || (a.loss - b.loss));
  if (shop) {  // label only your recipe and the most promising previewed moves
    order = [];
    if (shop.you) order.push(Object.assign(Object.create(shop.you), { _text: shop.you.in_box ? "Your recipe ✓ meets both targets" : "Your recipe", _sel: true }));
    for (const g of shop.ghosts) order.push(Object.assign(Object.create(g), { _text: g.short, _sel: false }));
  }
  const fs = compact ? 12 : 12.5, cwid = fs * 0.56;
  const inPlot = (b) => b.x >= m.l + 2 && b.x + b.w <= W - m.r && b.y >= m.t && b.y + b.h <= H - m.b - 2;
  const overlaps = (b) => placed.some((o) => b.x < o.x + o.w && b.x + b.w > o.x && b.y < o.y + o.h && b.y + b.h > o.y);
  for (const p of order) {
    const text = p._text, w = text.length * cwid + 4, hh = fs + 4;
    let best = null;
    outer: for (const rad of [11, 22, 36, 54, 76, 100, 130]) {
      for (const ang of [0, 180, -35, 35, -90, 90, -145, 145, -60, 60, -120, 120, -15, 15, 165, -165]) {
        const a = (ang * Math.PI) / 180;
        const cx = p._x + Math.cos(a) * rad, cy = p._y + Math.sin(a) * rad;
        const bx2 = Math.cos(a) >= 0.2 ? cx : Math.cos(a) <= -0.2 ? cx - w : cx - w / 2;
        const b = { x: bx2, y: cy - hh / 2, w, h: hh };
        if (inPlot(b) && !overlaps(b)) { best = { b, rad }; break outer; }
      }
    }
    if (!best) continue;
    placed.push(best.b);
    const tx = best.b.x + 2, ty = best.b.y + hh / 2 + fs * 0.35;
    if (best.rad > 22) {
      const ex = Math.max(best.b.x, Math.min(p._x, best.b.x + best.b.w)), ey = Math.max(best.b.y, Math.min(p._y, best.b.y + best.b.h));
      lab += `<line class="lead" x1="${p._x}" y1="${p._y}" x2="${ex}" y2="${ey}"/>`;
    }
    lab += `<text class="pl${sel && !p._sel && compact ? " dim" : ""}" x="${tx}" y="${ty}" style="font-size:${fs}px${p._sel ? ";font-weight:700" : ""}">${esc(text)}</text>`;
  }
  let mk = "";
  if (shop) {
    const tr = shop.you ? [...shop.trail, shop.you] : shop.trail;
    if (tr.length > 1) mk += `<path class="trail" d="${tr.map((p, i) => `${i ? "L" : "M"}${p._x} ${p._y}`).join("")}"/>`;
    for (const p of shop.trail) mk += `<circle class="trailpt" cx="${p._x}" cy="${p._y}" r="3.5"/>`;
    shop.ghosts.forEach((g, i) => {
      mk += `<g data-ghost="${i}"><circle class="ghost closer" cx="${g._x}" cy="${g._y}" r="5.5"/><circle cx="${g._x}" cy="${g._y}" r="10" fill="transparent" style="cursor:pointer"><title>${esc(g.short)}</title></circle></g>`;
    });
    if (shop.you) mk += `<circle class="halo" cx="${shop.you._x}" cy="${shop.you._y}" r="${R + 6}"/><circle class="you" cx="${shop.you._x}" cy="${shop.you._y}" r="${R + 1}"/>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = h + mk + lab;
    svg.onclick = (e) => { const g = e.target.closest("g[data-ghost]"); if (g) shop.onGhost(+g.dataset.ghost); };
    return;
  }
  for (const p of pts) {
    const c = css(FAM[p.group].color);
    if (p.id === sel) mk += `<circle class="halo" cx="${p._x}" cy="${p._y}" r="${R + 6}"/>`;
    mk += `<g data-id="${p.id}">${marker(FAM[p.group].shape, p._x, p._y, R, c, "mk" + (p.id === sel ? " sel" : ""))}<circle cx="${p._x}" cy="${p._y}" r="${R + 8}" fill="transparent" style="cursor:pointer"/></g>`;
  }
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = h + lab + mk;
  if (onSelect) svg.onclick = (e) => { const g = e.target.closest("g[data-id]"); if (g) onSelect(g.dataset.id); };
}

/* ================================================================== STEP 1: attack and protect */
/* One view: the frontier of every release rule, full width, with the selected rule's numbers above.
   Everything is precomputed. */
const FAM_ORDER = ["suppression", "rounding", "generalization", "dp"];
const FAM_SHORT = { suppression: "Suppress", rounding: "Suppress + round", generalization: "Generalize", dp: "DP" };
const S1 = { n: "285", sel: "p1", d: null };

$("#a-fam").innerHTML = FAM_ORDER.map((f) => `<button data-v="${f}"${f === "suppression" ? ' class="on"' : ""}>${FAM_SHORT[f]}</button>`).join("");
const a_n = seg("a-n", async (v) => {
  const lab = cur()?.label; S1.n = v;
  if (S2.on) { S2.gen++; setStatus("Loading cohort…"); S1.d = await frontierData(v); S2.trail = []; S2.history = []; return shop(S2.recipe, { push: false }); }
  select(null, lab);
});
// family switch lands on: k=10, round 5 (k=10), the first (lightest) generalization, DP ρ=0.1
const a_fam = seg("a-fam", (v) => { const g = S1.d.points.filter((p) => p.group === v); select(g[Math.min(v === "generalization" ? 0 : 1, g.length - 1)].id); });
$("#a-slider").addEventListener("input", (e) => select(S1.d.points.filter((p) => p.group === cur().group)[+e.target.value].id));
$("#a-ticks").addEventListener("click", (e) => { const t = e.target.closest("span[data-i]"); if (t) { $("#a-slider").value = t.dataset.i; $("#a-slider").dispatchEvent(new Event("input")); } });
/* Recommend: the most accurate rule inside the target box, or the closest one if none is inside. */
$("#a-rec").addEventListener("click", () => select(S1.d.recommended.id));
STEP_INIT[1] = () => select(S1.sel);

const cur = () => S1.d && S1.d.points.find((p) => p.id === S1.sel);

/* select a rule by id, or (after a cohort switch) by label */
async function select(id, label) {
  S1.d = await frontierData(S1.n);
  const p = (label && S1.d.points.find((q) => q.label === label)) || S1.d.points.find((q) => q.id === id) || S1.d.points[1];
  S1.sel = p.id; a_fam.set(p.group);
  renderStep1();
}

function renderStep1() {
  const d = S1.d, p = cur();
  if (!p || S2.on) return;
  const g = d.points.filter((q) => q.group === p.group), idx = g.indexOf(p);
  const sl = $("#a-slider"); sl.max = g.length - 1; sl.value = idx;
  $("#a-slabel").textContent = FAM[p.group].slabel || FAM[p.group].name;
  $("#a-ticks").innerHTML = g.map((q, i) => `<span data-i="${i}" class="${i === idx ? "on" : ""}">${esc(tickLabel(q))}</span>`).join("");
  // generalization is judged on the released (merged) groups, so it has its own count of small groups
  const small = p.small_groups ?? d.cohort.small_cells_1_9;
  $('[data-c="certain"]').innerHTML = `${fmtInt(p.certain)}<span class="of"> / ${fmtInt(small)}</span>`;
  // risk = share of the whole cohort sitting in a group of 1-9 whose exact count the attacker recovers
  $('[data-c="risk"]').textContent = pct(p.risk);
  $('[data-c="loss"]').textContent = pct(p.loss);
  drawFrontier($("#a-chart"), d, { sel: p.id, compact: true, onSelect: (id) => select(id) });
  $("#a-flegend").innerHTML = FAM_ORDER.map((f) => `<span>${mkSwatch(f)}${FAM[f].name}</span>`).join("") +
    `<span><svg class="mkr" viewBox="0 0 14 14"><rect x="1.5" y="1.5" width="11" height="11" fill="${css("--box")}" stroke="${css("--box-edge")}" stroke-width="1.5" stroke-dasharray="3 2"/></svg>Target zone</span>` +
    `<span><svg class="mkr" viewBox="0 0 14 14"><path d="M1 12H7V3H13" fill="none" stroke="${css("--ink-2")}" stroke-width="2" stroke-dasharray="2 3"/></svg>Pareto front</span>`;
}
redrawers.push(() => { if (!$("#step1").hidden && S1.d) renderStep1(); });


/* ================================================================== build your own ("window shopping") */
/* The user composes a recipe: which variables to drop, how to group race, k, and DP noise.
   The server scores it live; every one-step change is previewed as a ghost point. */
const VAR_NAME = { race: "Race", sex: "Sex", cni: "CNI", antimetabolite: "Antimetabolite", steroid: "Steroid", mtor: "mTOR inhibitor",
  belatacept: "Belatacept", atg: "ATG induction", il2ra: "IL-2RA induction", rejection: "Rejection" };
const LEVEL_SHORT = { "Black or African American": "Black", "American Indian or Alaska Native": "AIAN",
  "Native Hawaiian or Other Pacific Islander": "NHPI", cumulus__none: "Unknown" };
const shortLevel = (l) => LEVEL_SHORT[l] || l;
function shortText(t) {
  for (const [a, b] of Object.entries(LEVEL_SHORT)) t = t.split(a).join(b);
  for (const [a, b] of Object.entries(VAR_NAME)) t = t.replace(new RegExp(`\\b(drop|restore) ${a}\\b`), `$1 ${b}`);
  return t;
}
const S2 = { on: false, schema: null, recipe: null, sel: new Set(), you: null,
  trail: [], history: [], ghosts: [], gen: 0, moveTotal: 0, moveDone: 0 };
const rkey = (r) => JSON.stringify(r);
const clone = (r) => JSON.parse(JSON.stringify(r));
const raceGroups = (r) => r.groups.race || S2.schema.variables[0].levels.map((l) => [l]);

async function scoreRecipe(r, preview = false) {
  return getJSON(`/api/recipe/score?n=${S1.n}${preview ? "&preview=true" : ""}`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ recipe: r }) });
}

/* apply a recipe: score it, then preview every next move */
async function shop(r, { push = true } = {}) {
  const gen = ++S2.gen;
  if (push && S2.recipe) S2.history.push(S2.recipe);
  S2.recipe = r; S2.ghosts = []; S2.moveDone = 0; S2.moveTotal = 0; S2.sel.clear();
  renderBasket(); renderShopCards(null); setStatus(r.rho != null ? "Scoring (5 noise draws)…" : "Scoring…");
  const you = await scoreRecipe(r);
  if (gen !== S2.gen) return;
  S2.recipe = you.recipe; S2.you = you;
  const last = S2.trail[S2.trail.length - 1];
  if (!last || rkey(last.recipe) !== rkey(you.recipe)) S2.trail.push(you);
  renderBasket(); renderShopCards(you); drawShop();
  const mv = await getJSON(`/api/recipe/moves?n=${S1.n}`, { method: "POST", headers: { "content-type": "application/json" },
    body: JSON.stringify({ recipe: S2.recipe }) });
  if (gen !== S2.gen) return;
  S2.moveTotal = mv.length; setStatus(`Previewing next moves: 0 of ${mv.length}`);
  let i = 0, t = 0;
  const worker = async () => {
    while (i < mv.length && gen === S2.gen) {
      const m = mv[i++];
      let res;
      try { res = await scoreRecipe(m.recipe, true); } catch (e) { continue; }
      if (gen !== S2.gen) return;
      S2.ghosts.push(Object.assign(res, { kind: m.kind, short: shortText(m.label), closer: better(res, S2.you) }));
      S2.moveDone++;
      setStatus(S2.moveDone < S2.moveTotal ? `Previewing next moves: ${S2.moveDone} of ${S2.moveTotal}` : "");
      clearTimeout(t); t = setTimeout(() => { if (gen === S2.gen) drawShop(); }, 60);
    }
  };
  await Promise.all(Array.from({ length: 6 }, worker));
}
/* outside the target zone: closer to it; inside: still inside, and more accurate (or as accurate and safer) */
function better(g, y) {
  if (!y.in_box) return g.distance < y.distance - 1e-9;
  return g.in_box && (g.loss < y.loss - 1e-9 || (g.loss <= y.loss + 1e-9 && g.risk < y.risk - 1e-9));
}
const rank = (g) => (S2.you && S2.you.in_box ? g.loss + g.risk : g.distance);
function setStatus(t) { $("#b-status").textContent = t; }

function renderShopCards(p) {
  const dash = (sel, v) => ($(sel).innerHTML = v);
  if (!p) { ["certain", "risk", "loss"].forEach((c) => dash(`[data-c="${c}"]`, '<span class="wait">…</span>')); return; }
  dash('[data-c="certain"]', `${fmtInt(p.certain)}<span class="of"> / ${fmtInt(p.small_groups)}</span>`);
  dash('[data-c="risk"]', pct(p.risk));
  dash('[data-c="loss"]', pct(p.loss));
}

function drawShop() {
  if (!S2.on || !S1.d) return;
  // only the three most promising next moves are shown
  const best = S2.ghosts.filter((g) => g.closer).sort((a, b) => rank(a) - rank(b)).slice(0, 3);
  drawFrontier($("#a-chart"), S1.d, { compact: true, shop: { you: S2.you, trail: S2.trail.slice(0, -1), ghosts: best,
    onGhost: (i) => shop(best[i].recipe) } });
  $("#a-flegend").innerHTML =
    `<span><svg class="mkr" viewBox="-7 -7 14 14"><circle r="5" class="you-sw"/></svg>Your recipe</span>` +
    `<span><svg class="mkr" viewBox="-7 -7 14 14"><circle r="4.5" class="ghost-sw closer"/></svg>Suggested next moves (click one to take it)</span>` +
    `<span><svg class="mkr" viewBox="0 0 14 14"><path d="M1 7H13" stroke="${css("--axis")}" stroke-width="2"/></svg>Your path</span>` +
    `<span><svg class="mkr" viewBox="0 0 14 14"><rect x="1.5" y="1.5" width="11" height="11" fill="${css("--box")}" stroke="${css("--box-edge")}" stroke-width="1.5" stroke-dasharray="3 2"/></svg>Target zone</span>`;
}

function renderBasket() {
  const r = S2.recipe, sc = S2.schema;
  if (!r || !sc) return;
  const raceDropped = r.drop.includes("race");
  const gs = raceGroups(r);
  $("#b-race").innerHTML = raceDropped ? `<div class="muted">Race is not released.</div>` : gs.map((g, i) =>
    `<button type="button" class="chip${g.length > 1 ? " merged" : ""}${S2.sel.has(i) ? " on" : ""}" data-g="${i}">${esc(g.map(shortLevel).join(" + "))}${g.length > 1 ? ` <span class="x" data-split="${i}" title="Split">×</span>` : ""}</button>`).join("");
  $("#b-merge").disabled = raceDropped || S2.sel.size < 2;
  $("#b-merge").textContent = S2.sel.size >= 2 ? `Merge ${S2.sel.size} selected` : "Select levels to merge";
  $("#b-vars").innerHTML = sc.variables.map((v) => {
    const dropped = r.drop.includes(v.name);
    return `<button type="button" class="vchip${dropped ? " dropped" : ""}" data-tog="${v.name}" title="${dropped ? "Dropped: click to restore" : "Released: click to drop"}">${esc(VAR_NAME[v.name] || v.name)}</button>`;
  }).join("");
  $("#b-k").innerHTML = sc.k_steps.map((k) => `<button data-v="${k ?? "off"}" class="${k === r.k ? "on" : ""}">${k ?? "Off"}</button>`).join("");
  $("#b-rho").innerHTML = [`<button data-v="off" class="${r.rho == null ? "on" : ""}">Off</button>`]
    .concat(sc.rho_steps.map((x) => `<button data-v="${x}" class="${x === r.rho ? "on" : ""}">${x}</button>`)).join("");
  $("#b-undo").disabled = !S2.history.length;
}

/* basket events */
$("#b-race").addEventListener("click", (e) => {
  const sp = e.target.closest("[data-split]");
  if (sp) { const r = clone(S2.recipe), gs = raceGroups(r), i = +sp.dataset.split; r.groups.race = gs.filter((_, j) => j !== i).concat(gs[i].map((l) => [l])); return shop(r); }
  const c = e.target.closest("[data-g]"); if (!c) return;
  const i = +c.dataset.g; S2.sel.has(i) ? S2.sel.delete(i) : S2.sel.add(i); renderBasket();
});
$("#b-merge").addEventListener("click", () => {
  const r = clone(S2.recipe), gs = raceGroups(r), idx = [...S2.sel];
  r.groups.race = gs.filter((_, j) => !S2.sel.has(j)).concat([idx.flatMap((j) => gs[j])]);
  shop(r);
});
$("#b-vars").addEventListener("click", (e) => {
  const b = e.target.closest("[data-tog]"); if (!b) return;
  const v = b.dataset.tog, r = clone(S2.recipe);
  r.drop = r.drop.includes(v) ? r.drop.filter((d) => d !== v) : [...r.drop, v];
  shop(r);
});
$("#b-k").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && !b.classList.contains("on")) shop({ ...clone(S2.recipe), k: b.dataset.v === "off" ? null : +b.dataset.v }); });
$("#b-rho").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && !b.classList.contains("on")) shop({ ...clone(S2.recipe), rho: b.dataset.v === "off" ? null : +b.dataset.v }); });
$("#b-undo").addEventListener("click", () => { if (S2.history.length) { S2.trail.pop(); shop(S2.history.pop(), { push: false }); } });
$("#b-reset").addEventListener("click", () => { S2.history = []; S2.trail = []; shop({ groups: {}, drop: [], k: 10, rho: null }, { push: false }); });

async function setMode(build) {
  S2.on = build;
  $$(".presets-only").forEach((el) => (el.hidden = build));
  $$(".build-only").forEach((el) => (el.hidden = !build));
  $("#step1 .combo").classList.toggle("shopping", build);
  if (!build) { S2.gen++; return renderStep1(); }
  S1.d = await frontierData(S1.n);
  if (!S2.schema) S2.schema = await getJSON(`/api/recipe/schema?n=${S1.n}`);
  S2.trail = [];
  shop(S2.recipe || { groups: {}, drop: [], k: 10, rho: null }, { push: false });
}
seg("a-mode", (v) => setMode(v === "build"));
redrawers.push(() => { if (S2.on) drawShop(); });

/* ------------------------------------------------------------------ boot */
if (location.hash) history.replaceState(null, "", location.pathname);
STEP_INIT[1]();
requestAnimationFrame(redrawAll);
