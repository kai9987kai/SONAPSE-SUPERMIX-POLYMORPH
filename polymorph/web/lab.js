"use strict";
const byId = id => document.getElementById(id);
const lang = {en:"English", es:"Spanish", fr:"French", de:"German", it:"Italian", pt:"Portuguese"};
const runLabel = run => run.mode[0].toUpperCase() + run.mode.slice(1) + " · seed " + run.seed;
const format = value => ((100 * value).toFixed(1)) + "%";
const title = value => value.replaceAll("_", " ").replace(/^./, x => x.toUpperCase());
let trace, evidence, tick = 0, timer, manualMoves = [], worldParams, worldRequest = 0;
document.querySelectorAll(".languages").forEach(menu => {
  for (const [key, label] of Object.entries(lang)) menu.add(new Option(label, key));
});

async function api(endpoint, query = "") {
  const response = await fetch(endpoint + (query ? "?" + query : ""));
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? "Request failed");
  return data;
}
function state(id, text, error = false) {
  const node = byId(id);
  node.textContent = text;
  node.classList.toggle("error", error);
}
function drawBar(parent, name, value, max = 1) {
  const row = document.createElement("div");
  row.className = "bar-row";
  const label = document.createElement("span");
  label.textContent = name;
  const meter = document.createElement("progress");
  meter.max = max;
  meter.value = value;
  meter.setAttribute("aria-label", name);
  const number = document.createElement("span");
  number.textContent = max === 1 ? format(value) : String(value);
  row.append(label, meter, number);
  parent.append(row);
}
function addPair(container, term, value) {
  const dt = document.createElement("dt");
  const dd = document.createElement("dd");
  dt.textContent = term;
  dd.textContent = value;
  container.append(dt, dd);
}
function drawWorld() {
  if (!trace) return;
  const frame = trace.frames[tick];
  const {world, mask} = trace;
  const {width, height} = world.spec;
  const canvas = byId("map");
  const ctx = canvas.getContext("2d");
  const cell = Math.min((canvas.width-26)/width, (canvas.height-26)/height);
  const ox = (canvas.width-width*cell)/2;
  const oy = (canvas.height-height*cell)/2;
  const plot = (point, fill, size = 1) => {
    const inset = cell*(1-size)/2;
    ctx.fillStyle = fill;
    ctx.fillRect(ox+point[0]*cell+inset, oy+point[1]*cell+inset, cell*size, cell*size);
  };
  ctx.fillStyle = "#0a1312";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (mask[y][x] === ".") plot([x,y], (x+y)%2 ? "#1c3029" : "#20342e", .95);
    }
  }
  for (const p of world.wall) plot(p, "#43534d", .89);
  for (const p of world.portal) plot(p, "#bba4ff", .58);
  if (world.gate) plot(world.gate, frame.closed ? "#eb826d" : "#754c49", .78);
  const trail = trace.frames.slice(0, tick);
  for (const prior of trail) plot(prior.position, "#536b4f", .25);
  plot(world.goal, "#f5bf68", .65);
  const [x,y] = frame.position;
  ctx.fillStyle = "#bcf581";
  ctx.beginPath();
  ctx.arc(ox+(x+.5)*cell, oy+(y+.5)*cell, cell*.33, 0, 2*Math.PI);
  ctx.fill();
  byId("world-size").textContent = width + " × " + height + " · " + title(world.spec.geometry);
  byId("position").textContent = x + ", " + y;
  byId("action").textContent = trace.actions[frame.action] ?? "—";
  byId("gate").textContent = world.gate ? (frame.closed ? "Closed" : "Open") : "Absent";
  byId("timeline").value = tick;
  byId("clock").textContent = tick + " / " + (trace.frames.length-1);
  byId("play").disabled = trace.frames.length < 2;
  byId("step").disabled = tick === trace.frames.length-1;
  const sensor = byId("sensor");
  sensor.replaceChildren();
  for (const [i, value] of frame.sensor.slice(-25).entries()) {
    const cell = document.createElement("i");
    if (value === -1) cell.classList.add("block");
    if (value === 1) cell.classList.add("target");
    if (i === 12) cell.classList.add("center");
    sensor.append(cell);
  }
  const manual = worldParams.get("policy") === "manual";
  byId("ground-note").textContent = manual ? "Planner instruction at the current state." : "Planner instruction at the initial state.";
  const pair = (manual ? frame : trace.frames[0]).pair;
  byId("grounded").textContent = pair ? pair.path.join(" → ") || title(pair.verification_status) : "—";
  const probs = byId("probabilities");
  probs.replaceChildren();
  frame.probabilities?.forEach((p, i) => drawBar(probs, trace.actions[i], p));
  const outcome = world.success ? "Resource reached" : world.done ? "Time limit reached" :
      trace.preview_limit ? "Preview limit reached" : "Ready";
  state("world-state", tick === trace.frames.length-1 ? outcome : "Replay ready");
  byId("manual").querySelectorAll("button").forEach(button => button.disabled = world.done);
}
function pause() {
  clearInterval(timer);
  timer = null;
  byId("play").textContent = "Play";
}
async function loadWorld(reset = true) {
  pause();
  if (reset) {
    manualMoves = [];
    worldParams = new URLSearchParams(new FormData(byId("world-form")));
  }
  const version = ++worldRequest;
  const params = new URLSearchParams(worldParams);
  if (manualMoves.length) params.set("moves", manualMoves.join(","));
  state("world-state", "Generating world");
  try {
    const result = await api("/api/world", params);
    if (version !== worldRequest) return;
    trace = result;
    const manual = worldParams.get("policy") === "manual";
    byId("playback").hidden = manual;
    byId("manual").hidden = !manual;
    byId("manual").replaceChildren();
    trace.actions.forEach((name, index) => {
      const button = document.createElement("button");
      button.textContent = title(name);
      button.addEventListener("click", async () => {
        byId("manual").querySelectorAll("button").forEach(button => button.disabled = true);
        manualMoves.push(index);
        await loadWorld(false);
      });
      byId("manual").append(button);
    });
    tick = manual ? trace.frames.length-1 : 0;
    byId("timeline").max = trace.frames.length-1;
    drawWorld();
  } catch (error) {
    if (version === worldRequest) state("world-state", error.message, true);
  }
}
byId("world-form").addEventListener("submit", event => {
  event.preventDefault();
  loadWorld();
});
byId("play").addEventListener("click", () => {
  if (timer) return pause();
  if (tick >= trace.frames.length-1) tick = 0;
  byId("play").textContent = "Pause";
  timer = setInterval(() => {
    if (tick < trace.frames.length-1) {
      tick++;
      drawWorld();
    }
    if (tick >= trace.frames.length-1) pause();
  }, 125);
});
byId("step").addEventListener("click", () => {
  pause();
  tick++;
  drawWorld();
});
byId("timeline").addEventListener("input", event => {
  pause();
  tick = Number(event.target.value);
  drawWorld();
});
async function loadText() {
  try {
    state("text-state", "Generating example");
    const data = await api("/api/text", new URLSearchParams(new FormData(byId("text-form"))));
    byId("document").textContent = data.text;
    const answers = byId("answers");
    answers.replaceChildren();
    addPair(answers, "Queried key", data.query);
    addPair(answers, "Verified answer", data.answer);
    const names = {last:"Last symbol", bag:"Most common symbol", reader:"Selected reader"};
    for (const [key, value] of Object.entries(data.predictions)) addPair(answers, names[key], value);
    const probs = byId("text-probs");
    probs.replaceChildren();
    for (const [key,value] of Object.entries(data.probabilities ?? {})) drawBar(probs, key, value);
    state("text-state", data.tokens + " tokens · " + lang[data.language]);
  } catch (error) {
    state("text-state", error.message, true);
  }
}
byId("text-form").addEventListener("submit", event => {
  event.preventDefault();
  loadText();
});
function showCurriculum() {
  const run = evidence?.runs.find(run => run.checkpoint === byId("curriculum-run").value);
  const target = byId("curriculum");
  target.replaceChildren();
  if (!run) return;
  for (const [task, count] of Object.entries(run.visits)) drawBar(target, title(task), count, run.optimizer_steps);
  const details = document.createElement("dl");
  addPair(details, "Optimizer steps", run.optimizer_steps);
  addPair(details, "Examples", run.samples.toLocaleString());
  if (run.tokens) addPair(details, "Training tokens", run.tokens.toLocaleString());
  addPair(details, "Parameters", run.parameters.toLocaleString());
  addPair(details, "FP32 weights", (run.weight_bytes/1024).toFixed(1) + " KiB");
  addPair(details, "Final training loss", run.final_20_mean_loss.toFixed(3));
  target.append(details);
}
function showEvidence() {
  if (!evidence?.available) return;
  const kind = byId("task-kind").value;
  const runs = evidence.runs.filter(run => run.kind === kind);
  const table = document.createElement("table");
  const profiles = Object.keys(runs[0].scores);
  const head = table.createTHead().insertRow();
  for (const label of ["Policy", ...profiles.map(title)]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  const add = (name, getScore) => {
    const row = body.insertRow();
    row.insertCell().textContent = name;
    for (const profile of profiles) row.insertCell().textContent = format(getScore(profile));
  };
  for (const arm of [...new Set(runs.map(run => run.mode))]) {
    const group = runs.filter(run => run.mode === arm);
    add(title(arm), p => group.reduce((sum, run) => sum + run.scores[p], 0)/group.length);
  }
  for (const [control, values] of Object.entries(evidence.baselines[kind])) add(title(control), p => values[p]);
  const wrap = document.createElement("div");
  wrap.className = "table-wrap";
  wrap.append(table);
  byId("results").replaceChildren(wrap);
  const select = byId("curriculum-run");
  select.replaceChildren();
  runs.forEach(run => select.add(new Option(runLabel(run), run.checkpoint)));
  showCurriculum();
}
byId("task-kind").addEventListener("change", showEvidence);
byId("curriculum-run").addEventListener("change", showCurriculum);
function showReaderStudy(study) {
  byId("reader-evidence").hidden = false;
  byId("reader-effect").textContent = "Query mask vs unrestricted attention on long contexts · " +
      (study.mean_long_effect * 100).toFixed(2) + " percentage points";
  const table = document.createElement("table");
  const lengths = Object.keys(study.runs[0].scores);
  const head = table.createTHead().insertRow();
  for (const label of ["Reader", ...lengths.map(length => length + " tokens")]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    head.append(th);
  }
  const body = table.createTBody();
  const add = (name, get) => {
    const row = body.insertRow();
    row.insertCell().textContent = name;
    lengths.forEach(length => row.insertCell().textContent = format(get(length)));
  };
  for (const arm of [...new Set(study.runs.map(run => run.arm))]) {
    const runs = study.runs.filter(run => run.arm === arm);
    add(title(arm), length => runs.reduce((sum, run) => sum + run.scores[length], 0) / runs.length);
  }
  for (const [name, scores] of Object.entries(study.baselines)) add(title(name), p => scores[p]);
  byId("reader-results").replaceChildren(table);
  for (const run of study.runs) {
    byId("reader").add(new Option(title(run.arm) + " study · seed " + run.seed, "study/" + run.file));
  }
}
function showNavigationRepair(study) {
  byId("repair-evidence").hidden = false;
  byId("repair-effect").textContent = "12-entry history vs action mask on held-out worlds · +" +
      (study.primary_mean_effect * 100).toFixed(2) + " percentage points";
  const table = document.createElement("table");
  const profiles = Object.keys(study.reactive_scores);
  const head = table.createTHead().insertRow();
  for (const name of ["Policy", ...profiles.map(title)]) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = name;
    head.append(th);
  }
  const body = table.createTBody();
  const add = (label, score) => {
    const row = body.insertRow();
    row.insertCell().textContent = label;
    profiles.forEach(profile => row.insertCell().textContent = format(score(profile)));
  };
  for (const mode of [...new Set(study.runs.map(run => run.mode))]) {
    const runs = study.runs.filter(run => run.mode === mode);
    add(title(mode), p => runs.reduce((sum, run) => sum + run.scores[p], 0) / runs.length);
  }
  add("Reactive", p => study.reactive_scores[p]);
  byId("repair-results").replaceChildren(table);
}
document.querySelectorAll("nav button").forEach(button => {
  button.addEventListener("click", () => {
    pause();
    document.querySelectorAll("nav button").forEach(item => item.removeAttribute("aria-current"));
    button.setAttribute("aria-current", "page");
    document.querySelectorAll(".page").forEach(page => page.hidden = page.id !== button.dataset.page);
    if (button.dataset.page === "text" && !byId("document").textContent) loadText();
  });
});
async function init() {
  loadWorld();
  try {
    evidence = await api("/api/results");
    if (!evidence.available) {
      byId("download").hidden = true;
      byId("results").textContent = "No receipt was loaded. The world and text generators remain available.";
      return;
    }
    for (const run of evidence.runs) {
      byId(run.kind === "world" ? "world-policy" : "reader").add(new Option(runLabel(run), run.checkpoint));
    }
    for (const [key, label] of [["world_ood","Navigation OOD"],["world_clean","Navigation clean"],["text_ood","Text OOD"]]) {
      const summary = evidence.comparisons[key];
      if (!summary) continue;
      const card = document.createElement("div");
      card.className = "panel metric";
      const name = document.createElement("span");
      name.textContent = label + " · adaptive vs uniform";
      const value = document.createElement("strong");
      const pp = n => (n > 0 ? "+" : "") + (100*n).toFixed(2) + " pp";
      value.textContent = pp(summary.mean);
      const interval = document.createElement("small");
      interval.textContent = "95% seed bootstrap " + summary.bootstrap_95.map(pp).join(" to ");
      card.append(name, value, interval);
      byId("metrics").append(card);
    }
    showEvidence();
    if (evidence.reader_study) showReaderStudy(evidence.reader_study);
    if (evidence.navigation_repair) showNavigationRepair(evidence.navigation_repair);
  } catch (error) {
    byId("results").textContent = error.message;
  }
}
init();

