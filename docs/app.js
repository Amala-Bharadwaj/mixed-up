const N_ORDER = 6;
const N_MIXED = 6;
const N_LOOK = 4;
const SAMPLE_TITLE = "Quadratic Equations";
const TOKEN = /[a-z]+|\d+|[^\sa-z\d]/g;

const $ = (id) => document.getElementById(id);
const state = { bank: null, model: null, bankVecs: null, tonight: null, pasted: null, rounds: [], round: 0, pos: 0, results: [[], []], usedMixKeys: new Set() };

const shuffle = (a) => {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
};
const pct = (x) => `${Math.round(x * 100)} percent`;
const secName = (s) => `${s.number} ${s.title}`;

async function load() {
  const [bank, metrics] = await Promise.all([
    fetch("data/bank.json").then((r) => r.json()),
    fetch("data/metrics.json").then((r) => r.json()),
  ]);
  state.bank = bank;
  bank.bySection = bank.sections.map(() => []);
  bank.exercises.forEach((e, i) => { e.i = i; bank.bySection[e.section].push(e); });

  const sel = $("sectionSelect");
  let group = null;
  for (const s of bank.sections) {
    if (!group || group.label !== `Chapter ${s.chapter_no}: ${s.chapter}`) {
      group = document.createElement("optgroup");
      group.label = `Chapter ${s.chapter_no}: ${s.chapter}`;
      sel.appendChild(group);
    }
    const o = document.createElement("option");
    o.value = s.id;
    o.textContent = `${s.number} ${s.title} (${bank.bySection[s.id].length} problems)`;
    group.appendChild(o);
  }
  const sample = bank.sections.find((s) => s.title === SAMPLE_TITLE);
  if (sample) sel.value = sample.id;

  const h = metrics.held_out_exercise_sets;
  $("modelNote").textContent =
    `How the look-alikes are chosen: a TF-IDF and logistic regression model trained on ${metrics.n_exercises.toLocaleString()} exercises from ${metrics.n_sections} sections names the right section for ${pct(h.top1)} of held-out exercises from exercise sets it never saw (${pct(h.top3)} within its top three guesses), against ${pct(h.majority_baseline)} for always guessing the most common section. Look-alikes are the nearest problems by text similarity that come from a different, earlier section.`;
}

function tokens(text) {
  const t = text.toLowerCase().replace(/\u2212/g, "-").replace(/\^\s*\(?\s*([a-z0-9]+)\s*\)?/g, " ^ ( $1 ) ").match(TOKEN) || [];
  const out = t.slice();
  for (let i = 0; i + 1 < t.length; i++) out.push(t[i] + " " + t[i + 1]);
  return out;
}

function vectorize(text) {
  const m = state.model;
  const tf = new Map();
  for (const tok of tokens(text)) {
    const j = m.index.get(tok);
    if (j !== undefined) tf.set(j, (tf.get(j) || 0) + 1);
  }
  let norm = 0;
  const v = new Map();
  for (const [j, c] of tf) {
    const w = (1 + Math.log(c)) * m.idf[j];
    v.set(j, w);
    norm += w * w;
  }
  norm = Math.sqrt(norm) || 1;
  for (const [j, w] of v) v.set(j, w / norm);
  return v;
}

async function ensureModel() {
  if (state.model) return;
  const m = await fetch("data/model.json").then((r) => r.json());
  m.index = new Map(m.vocab.map((w, i) => [w, i]));
  state.model = m;
  state.bankVecs = state.bank.exercises.map((e) => vectorize(e.text));
}

function predict(v) {
  const m = state.model;
  const scores = m.coef.map((row, k) => {
    let s = m.intercept[k];
    for (const [j, w] of v) s += row[j] * w;
    return s;
  });
  const mx = Math.max(...scores);
  const ex = scores.map((s) => Math.exp(s - mx));
  const z = ex.reduce((a, b) => a + b, 0);
  return ex.map((e, k) => ({ section: m.classes[k], p: e / z })).sort((a, b) => b.p - a.p);
}

function cosine(a, b) {
  let s = 0;
  const [small, big] = a.size < b.size ? [a, b] : [b, a];
  for (const [j, w] of small) { const u = big.get(j); if (u) s += w * u; }
  return s;
}

async function guessSection() {
  const text = $("pasteBox").value.trim();
  const out = $("guessOut");
  if (!text) { out.innerHTML = "<p>Paste a problem first.</p>"; return; }
  out.innerHTML = "<p>Reading the problem...</p>";
  await ensureModel();
  const v = vectorize(text);
  if (!v.size) { out.innerHTML = "<p>None of those words or symbols appear in the book's exercises. Try writing it the way the book would, for example x^2 - 4 = 0.</p>"; return; }
  const top = predict(v).slice(0, 3);
  out.innerHTML = "<p>The closest sections in the book. Pick the one your homework is from:</p>";
  for (const g of top) {
    const s = state.bank.sections[g.section];
    const b = document.createElement("button");
    b.className = "guess-row";
    b.innerHTML = `<span class="pct">${Math.round(g.p * 100)}%</span><span>${secName(s)}<small>Chapter ${s.chapter_no}: ${s.chapter}</small></span>`;
    b.onclick = () => begin(s.id, { text, v });
    out.appendChild(b);
  }
}

function pickOrder(T, avoid = new Set()) {
  const pool = state.bank.bySection[T].filter((e) => !avoid.has(e.i));
  const answered = shuffle(pool.filter((e) => e.answer_html));
  const rest = shuffle(pool.filter((e) => !e.answer_html));
  return answered.concat(rest).slice(0, N_ORDER);
}

function pickLookalikes(T, seeds, extra = []) {
  const ex = state.bank.exercises;
  const cand = [...extra];
  for (const e of seeds) for (const [j, sim] of e.look) cand.push({ j, sim, from: e.i });
  cand.sort((a, b) => b.sim - a.sim);
  const seen = new Set();
  const pool = [];
  for (const c of cand) {
    if (seen.has(c.j) || ex[c.j].section === T) continue;
    seen.add(c.j);
    pool.push(c);
  }
  const top = shuffle(pool.slice(0, 24));
  top.sort((a, b) => (state.usedMixKeys.has(a.j) - state.usedMixKeys.has(b.j)) || (!!ex[b.j].answer_html - !!ex[a.j].answer_html));
  const out = [];
  const secs = new Set();
  for (const c of top) {
    if (secs.has(ex[c.j].section)) continue;
    secs.add(ex[c.j].section);
    out.push(c);
    if (out.length === N_LOOK) break;
  }
  return out;
}

async function begin(T, pasted = null) {
  state.tonight = T;
  state.pasted = pasted;
  const bank = state.bank;
  const order = pickOrder(T).map((e) => ({ e }));
  if (pasted) order[0] = { e: { i: -1, section: T, html: `<p>${escapeHtml(pasted.text)}</p>`, instruction_html: "", answer_html: null, guess: [] } };

  let extra = [];
  if (pasted) {
    await ensureModel();
    extra = state.bankVecs.map((v, j) => ({ j, sim: cosine(pasted.v, v), from: -1 }))
      .filter((c) => bank.exercises[c.j].section < T || T === 0)
      .sort((a, b) => b.sim - a.sim).slice(0, 6);
  }
  const used = new Set(order.map((o) => o.e.i));
  const looks = pickLookalikes(T, bank.bySection[T], extra);
  looks.forEach((c) => state.usedMixKeys.add(c.j));
  const fill = pickOrder(T, used).slice(0, N_MIXED - looks.length).map((e) => ({ e }));
  const mixed = shuffle(looks.map((c) => ({ e: bank.exercises[c.j], look: c })).concat(fill));

  state.rounds = [order, mixed];
  state.results = [[], []];
  state.round = 0;
  state.pos = 0;
  show("quiz");
  render();
}

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function show(id) {
  for (const s of ["start", "quiz", "result"]) $(s).hidden = s !== id;
  window.scrollTo({ top: 0 });
}

function optionsFor(e) {
  const T = state.tonight;
  const ids = [e.section, T];
  for (const g of e.guess || []) ids.push(g);
  for (const t of state.bank.bySection[T].slice(0, 30)) for (const [j] of t.look) ids.push(state.bank.exercises[j].section);
  return shuffle([...new Set(ids)].slice(0, 4));
}

function render() {
  const round = state.rounds[state.round];
  const item = round[state.pos];
  const e = item.e;
  const T = state.bank.sections[state.tonight];
  const mixed = state.round === 1;

  $("roundLabel").textContent = mixed ? "Round 2 of 2: Mixed" : "Round 1 of 2: In order";
  $("roundSub").textContent = mixed
    ? "Labels torn off. Some of these are from tonight's section and some only look like it."
    : `Homework style. Every problem here is from ${secName(T)}.`;
  const dots = $("dots");
  dots.innerHTML = "";
  round.forEach((_, k) => {
    const li = document.createElement("li");
    const r = state.results[state.round][k];
    li.className = r === undefined ? (k === state.pos ? "now" : "") : r ? "ok" : "no";
    li.setAttribute("aria-label", `Problem ${k + 1}`);
    dots.appendChild(li);
  });

  const card = $("card");
  card.classList.toggle("mixed", mixed);
  card.classList.remove("enter");
  void card.offsetWidth;
  card.classList.add("enter");
  $("cardTag").textContent = mixed ? `Problem ${state.pos + 1}: source hidden` : `Problem ${state.pos + 1}: ${T.number} ${T.title}`;
  $("problem").innerHTML = e.html;
  $("instrBox").hidden = !e.instruction_html;
  $("instrBox").open = false;
  $("instr").innerHTML = e.instruction_html || "";
  $("feedback").innerHTML = "";
  $("answer").hidden = true;
  $("revealBtn").hidden = true;
  $("nextBtn").hidden = true;

  const opts = $("options");
  opts.innerHTML = "";
  optionsFor(e).forEach((sid, k) => {
    const b = document.createElement("button");
    b.className = "opt";
    b.dataset.sid = sid;
    b.innerHTML = `<span class="k">${k + 1}</span><span>${state.bank.sections[sid].title}</span>`;
    b.onclick = () => choose(sid);
    opts.appendChild(b);
  });
}

function choose(sid) {
  const item = state.rounds[state.round][state.pos];
  if (state.results[state.round][state.pos] !== undefined) return;
  const e = item.e;
  const ok = sid === e.section;
  state.results[state.round][state.pos] = ok;
  for (const b of $("options").children) {
    b.disabled = true;
    const s = +b.dataset.sid;
    if (s === e.section) b.classList.add("right");
    else if (s === sid) b.classList.add("wrong");
  }
  const src = state.bank.sections[e.section];
  const where = state.round === 1 ? ` It comes from section ${secName(src)}, chapter ${src.chapter_no}.` : "";
  $("feedback").innerHTML = ok
    ? `<span class="mark ok">Right.</span>${where}`
    : `<span class="mark">Not this one.</span> It needs ${src.title}.${where}`;
  $("dots").children[state.pos].className = ok ? "ok" : "no";
  $("revealBtn").hidden = false;
  $("nextBtn").hidden = false;
  $("nextBtn").textContent = state.pos === state.rounds[state.round].length - 1 ? (state.round === 0 ? "Start the mixed round" : "See my gap") : "Next problem";
  $("nextBtn").focus();
}

function reveal() {
  const e = state.rounds[state.round][state.pos].e;
  const a = $("answer");
  a.innerHTML = e.answer_html
    ? `<span class="lab">From the book's answer key</span>${e.answer_html}`
    : `<span class="lab">No printed answer</span><p>The book prints answers for odd-numbered exercises only, and this one has none.</p>`;
  a.hidden = false;
  $("revealBtn").hidden = true;
}

function next() {
  if (state.pos < state.rounds[state.round].length - 1) { state.pos++; render(); return; }
  if (state.round === 0) { state.round = 1; state.pos = 0; render(); return; }
  finish();
}

function finish() {
  const [ro, rm] = state.results;
  const o = ro.filter(Boolean).length, m = rm.filter(Boolean).length;
  $("scoreOrder").textContent = o; $("nOrder").textContent = ro.length;
  $("scoreMixed").textContent = m; $("nMixed").textContent = rm.length;
  $("barOrder").style.width = "0"; $("barMixed").style.width = "0";
  show("result");
  requestAnimationFrame(() => requestAnimationFrame(() => {
    $("barOrder").style.width = `${(100 * o) / ro.length}%`;
    $("barMixed").style.width = `${(100 * m) / rm.length}%`;
  }));
  const fo = o / ro.length, fm = m / rm.length;
  $("gapLine").textContent = fm < fo
    ? `You lost ${Math.round((fo - fm) * rm.length)} of ${rm.length} methods once the chapter stopped telling you. That gap is what a mixed test finds.`
    : fm === fo
      ? "No gap this time. Run a new mix to check it holds up."
      : "You did better mixed than in order this time. Run a new mix to check it holds up.";

  const T = state.bank.sections[state.tonight];
  const trail = $("trail");
  trail.innerHTML = "";
  state.rounds[1].forEach((it, k) => {
    const s = state.bank.sections[it.e.section];
    const li = document.createElement("li");
    const note = it.look
      ? `From <b>${secName(s)}</b>. Planted because it looks like tonight's ${T.title} problems (text similarity ${it.look.sim.toFixed(2)}).`
      : `From tonight's section, <b>${secName(s)}</b>.`;
    li.innerHTML = `<span class="m ${rm[k] ? "ok" : "no"}">${rm[k] ? "&#10003;" : "&#10007;"}</span><div class="p">${it.e.html}</div><div class="s">${note}</div>`;
    trail.appendChild(li);
  });
}

$("startBtn").onclick = () => begin(+$("sectionSelect").value);
$("sampleBtn").onclick = () => {
  const s = state.bank.sections.find((x) => x.title === SAMPLE_TITLE);
  begin(s.id);
};
$("guessBtn").onclick = guessSection;
$("revealBtn").onclick = reveal;
$("nextBtn").onclick = next;
$("againBtn").onclick = () => begin(state.tonight, state.pasted);
$("homeBtn").onclick = () => show("start");
document.addEventListener("keydown", (ev) => {
  if ($("quiz").hidden || ev.target.tagName === "TEXTAREA") return;
  const k = +ev.key;
  if (k >= 1 && k <= 4) {
    const b = $("options").children[k - 1];
    if (b && !b.disabled) b.click();
  }
});
load();
