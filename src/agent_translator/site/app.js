import { sip, visit } from "./bee.js?v=2";
import { Anemone, blade, Daisy, Lavender, make, stem } from "./flowers.js?v=2";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const MOST_TERMS = 12;
const EXAMPLES = [
  { name: "Spanish", code: "es", own: "Español", word: "TRADUCIR" },
  { name: "French", code: "fr", own: "Français", word: "TRADUIRE" },
  { name: "Hindi", code: "hi", own: "हिन्दी", word: "अनुवाद" },
];

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

/* ---------- The garden in the hero ---------- */

const garden = $("garden");
const back = make("g", {}, garden), front = make("g", {}, garden);
for (const [from, to, bend] of [[[700, 800], [575, 500], -30], [[930, 800], [905, 480], 20], [[1010, 800], [1150, 520], 50]])
  blade(back, { from, to, bend, shade: 1 });
stem(back, "M1000,800 C1012,660 1040,520 1036,360", 9);
stem(front, "M800,800 C806,700 786,590 792,450", 12);
stem(front, "M640,800 C640,750 622,710 612,660", 8);
stem(front, "M1070,800 C1074,750 1090,700 1092,640", 8);
for (const [from, to, bend] of [[[770, 800], [690, 590], -24], [[830, 800], [950, 600], 34], [[600, 800], [520, 690], -20], [[1090, 800], [1175, 660], 24]])
  blade(front, { from, to, bend });
const flowers = [
  { bloom: new Lavender(back, { x: 655, y: 520, size: 2, tilt: -9 }), rest: 0.4 },
  { bloom: new Lavender(back, { x: 925, y: 560, size: 1.9, tilt: 6 }), rest: 0.4 },
  { bloom: new Daisy(back, { x: 1036, y: 350, size: 1.35 }), rest: 0.6 },
  { bloom: new Anemone(front, { x: 792, y: 420, size: 2 }), rest: 0.6 },
  { bloom: new Daisy(front, { x: 610, y: 650, size: 0.95 }), rest: 0.6 },
  { bloom: new Anemone(front, { x: 1092, y: 625, size: 1.1 }), rest: 0.6 },
];

// The bee comes to a flower you point at. A click opens the flower; another click lets it rest again.
for (const flower of flowers) {
  const { root, core } = flower.bloom;
  flower.level = 0;
  root.classList.add("bloomer");
  root.addEventListener("pointerenter", () => { flower.near = true; visit(core); });
  root.addEventListener("pointerleave", () => { flower.near = false; });
  root.addEventListener("click", () => {
    flower.full = !flower.full;
    flower.full ? sip(core) : visit(core);
    if (calm) flower.bloom.set(flower.full ? 1 : flower.rest);
  });
}

const pointer = { x: 0, y: 0 }, eased = { x: 0, y: 0 };
addEventListener("pointermove", (e) => {
  pointer.x = (e.clientX / innerWidth) * 2 - 1;
  pointer.y = (e.clientY / innerHeight) * 2 - 1;
}, { passive: true });

let heroVisible = true;
new IntersectionObserver(([entry]) => { heroVisible = entry.isIntersecting; }).observe(garden);

const word = $("word");
const started = performance.now();
let before = started;
function drawHero(now) {
  if (heroVisible) {
    eased.x += (pointer.x - eased.x) * 0.06;
    eased.y += (pointer.y - eased.y) * 0.06;
    const seconds = (now - started) / 1000;
    const share = 1 - Math.exp(-Math.min(100, now - before) / 380); // the same speed on every screen
    before = now;
    flowers.forEach((flower, i) => {
      const goal = seconds < i * 0.15 ? 0 : flower.full ? 1 : flower.rest + (flower.near ? 0.15 : 0);
      if (Math.abs(goal - flower.level) > 0.002) flower.bloom.set((flower.level += (goal - flower.level) * share));
      flower.bloom.lean(eased.x * 4 + Math.sin(seconds * 0.7 + i * 2) * 1.3);
    });
    back.setAttribute("transform", `translate(${(-eased.x * 14).toFixed(1)} 0)`);
    front.setAttribute("transform", `translate(${(eased.x * 12).toFixed(1)} 0)`);
    word.style.translate = `${(-eased.x * 8).toFixed(1)}px 0`;
  }
  requestAnimationFrame(drawHero);
}
if (calm) flowers.forEach(({ bloom, rest }) => bloom.set(rest));
else requestAnimationFrame(drawHero);

// The big word always fills the width, whatever the language.
function fitWord() {
  const span = word.firstElementChild;
  word.style.fontSize = "100px";
  word.style.fontSize = `${Math.min((100 * word.clientWidth) / span.offsetWidth, innerHeight * 0.62)}px`;
}
addEventListener("resize", fitWord);
document.fonts.ready.then(fitWord);

/* ---------- Showing a document next to its translation ---------- */

function writeRuns(node, runs) {
  for (const run of runs) {
    let part = document.createTextNode(run.text);
    for (const [on, tag] of [[run.italic, "i"], [run.bold, "b"]])
      if (on) { const wrap = el(tag); wrap.append(part); part = wrap; }
    if (run.color || run.size || run.underline) {
      const wrap = el("span");
      if (run.color) wrap.style.color = run.color;
      if (run.size) wrap.style.fontSize = `${run.size}em`;
      if (run.underline) wrap.style.textDecoration = "underline";
      wrap.append(part);
      part = wrap;
    }
    node.append(part);
  }
}

const isDark = (color) => {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(color.slice(i, i + 2), 16));
  return r * 0.3 + g * 0.59 + b * 0.11 < 110;
};
function paint(node, fill) {
  node.style.backgroundColor = fill;
  node.style.color = isDark(fill) ? "#fff" : "#1f2937";
}

function writeParagraph(box, block, pictures) {
  const p = el("p");
  // Titles and headings already have their own size on this page.
  writeRuns(p, block.kind === "text" ? block.runs : block.runs.map((run) => ({ ...run, size: null })));
  if (block.align) p.style.textAlign = block.align;
  if (block.line) { p.style.borderBottom = `2px solid ${block.line}`; p.style.paddingBottom = "6px"; }
  if (block.fill) { paint(p, block.fill); p.style.padding = "8px 12px"; }
  if (block.bullet) p.classList.add("bullet");
  if (block.runs.length) box.append(p);
  for (const picture of block.pictures || []) {
    const data = pictures?.[picture.id];
    if (!data) {
      box.append(el("p", "no-picture", "There is a chart or drawing here that a browser cannot show. It is in the Word file."));
      continue;
    }
    const img = el("img");
    img.src = data;
    img.alt = picture.alt || "Figure from the document";
    if (picture.width) img.style.width = `${picture.width}%`;
    box.append(img);
  }
}

const textOf = (block) => (block.runs || []).map((r) => r.text).join("").trim();

function sheet(blocks, label, lang, pictures, corrections) {
  const page = el("article", "sheet");
  page.lang = lang;
  page.append(el("p", "sheet-label", label));
  blocks.forEach((block, i) => {
    const box = el("div", `block ${block.kind}`);
    box.dataset.pair = i;
    if (block.kind === "table") {
      const table = el("table");
      for (const row of block.rows) {
        const tr = table.insertRow();
        for (const cell of row) {
          const td = tr.insertCell();
          if (cell.span) td.colSpan = cell.span;
          if (cell.fill) paint(td, cell.fill);
          if (cell.bar) td.style.borderLeft = `5px solid ${cell.bar}`;
          for (const paragraph of cell.paragraphs) writeParagraph(td, paragraph, pictures);
        }
      }
      box.append(table);
    } else {
      writeParagraph(box, block, pictures);
      const fix = corrections?.find((c) => c.final.trim() === textOf(block));
      if (fix) {
        box.classList.add("fixed");
        const details = el("details", "fix");
        details.append(el("summary", "", "Corrected after review"), el("p", "why", fix.problem));
        const draft = el("p", "draft");
        draft.append(el("span", "", "First draft: "), fix.draft);
        details.append(draft);
        box.append(details);
      }
    }
    page.append(box);
  });
  return page;
}

// Marks every occurrence of a term without changing the text.
function mark(root, term) {
  const ranges = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const wanted = term.toLowerCase();
  while (walker.nextNode()) {
    const node = walker.currentNode, text = node.data.toLowerCase();
    if (node.parentElement.closest(".fix, .sheet-label")) continue;
    for (let at = text.indexOf(wanted); at >= 0; at = text.indexOf(wanted, at + wanted.length)) {
      const range = new Range();
      range.setStart(node, at);
      range.setEnd(node, at + wanted.length);
      ranges.push(range);
    }
  }
  return ranges;
}

function showComparison(view, result, language, lang) {
  view.replaceChildren();
  const terms = Object.entries(result.glossary || {}).slice(0, MOST_TERMS);
  const pages = el("div", "pages");
  const left = sheet(result.original, "English", "en", result.pictures);
  const right = sheet(result.translated, language, lang, result.pictures, result.corrections);
  pages.append(left, right);

  const point = (e, on) => {
    const box = e.target.closest?.("[data-pair]");
    if (box) pages.querySelectorAll(`[data-pair="${box.dataset.pair}"]`).forEach((b) => b.classList.toggle("lit", on));
  };
  pages.addEventListener("pointerover", (e) => point(e, true));
  pages.addEventListener("pointerout", (e) => point(e, false));

  if (terms.length) {
    const list = el("div", "terms");
    list.append(el("h3", "", "Glossary"));
    for (const [term, translation] of terms) {
      const button = el("button", "term");
      button.type = "button";
      button.append(el("span", "", term), el("em", "", translation));
      const show = () => {
        list.querySelectorAll(".term").forEach((t) => t.classList.toggle("on", t === button));
        if (window.Highlight) CSS.highlights.set("term", new Highlight(...mark(left, term), ...mark(right, translation)));
      };
      const hide = () => { button.classList.remove("on"); window.Highlight && CSS.highlights.delete("term"); };
      button.addEventListener("pointerenter", show);
      button.addEventListener("focus", show);
      button.addEventListener("click", show);
      button.addEventListener("pointerleave", hide);
      button.addEventListener("blur", hide);
      list.append(button);
    }
    view.append(list);
  }
  view.append(pages);
}

/* ---------- The example ---------- */

async function chooseLanguage(choice) {
  document.querySelectorAll("[data-languages] button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.code === choice.code));
  word.firstElementChild.textContent = choice.word;
  word.lang = choice.code;
  fitWord();
  if ($("target").options.length) $("target").value = choice.name;
  try {
    const reply = await fetch(`example/bees_${choice.code}.json`);
    if (!reply.ok) throw new Error();
    const data = await reply.json();
    showComparison($("example-view"), data, choice.own, choice.code);
    showWork(data, choice);
    const note = $("example-note");
    note.replaceChildren(`Real output of the three agents with ${data.model.split("/").pop()}, not edited. `);
    if (data.check.length) note.append(`Still disputed by the reviewer: ${data.check.length}. `);
    const link = el("a", "", "Download this translation");
    link.href = `example/bees_${choice.code}.docx`;
    note.append(link);
  } catch {
    $("example-view").replaceChildren(el("p", "note", "This example could not be loaded. Reload the page to try again."));
  }
}

for (const group of document.querySelectorAll("[data-languages]"))
  for (const choice of EXAMPLES) {
    const button = el("button", "", choice.own);
    button.type = "button";
    button.lang = choice.code;
    button.dataset.code = choice.code;
    button.addEventListener("click", () => chooseLanguage(choice));
    group.append(button);
  }

/* ---------- The agents: one kind of flower each ---------- */

const RESTING = 0.45; // the same for all three, so no agent looks further along than another
const KINDS = {
  glossary: (svg) => new Lavender(svg, { y: -58, size: 1.3 }),
  translator: (svg) => new Anemone(svg, { y: -92, size: 1.12 }),
  reviewer: (svg) => new Daisy(svg, { y: -92, size: 1.16 }),
};
for (const button of document.querySelectorAll("[data-agent]")) {
  const svg = button.querySelector("svg"), work = $(button.getAttribute("aria-controls"));
  if (button.dataset.agent !== "glossary") stem(svg, "M0,104 C5,60 -4,-20 0,-80", 5, "#54704f");
  blade(svg, { from: [0, 104], to: [-62, 14], bend: -16, width: 13 });
  blade(svg, { from: [0, 104], to: [66, 30], bend: 16, width: 13 });
  const flower = KINDS[button.dataset.agent](svg);
  flower.set(RESTING);
  const shown = () => button.getAttribute("aria-expanded") === "true";
  button.addEventListener("pointerenter", () => { visit(flower.core); if (!shown()) open(flower, 0.62); });
  button.addEventListener("pointerleave", () => { if (!shown()) open(flower, RESTING); });
  button.addEventListener("focus", () => visit(flower.core));
  button.addEventListener("click", () => {
    const show = !shown();
    button.setAttribute("aria-expanded", show);
    work.hidden = !show;
    open(flower, show ? 1 : RESTING);
    show ? sip(flower.core) : visit(flower.core);
  });
}

// What each agent really did for the example that is on the page.
function showWork(data, choice) {
  const quote = (text, lang) => { const p = el("p", "quote", text); p.lang = lang; return p; };
  const terms = Object.entries(data.glossary);
  const list = el("ul");
  for (const [term, translation] of terms.slice(0, 5)) {
    const item = el("li", "", `${term} `);
    const own = el("em", "", translation);
    own.lang = choice.code;
    item.append(own);
    list.append(item);
  }
  $("work-glossary").replaceChildren(el("h4", "", `It chose ${terms.length} terms for ${choice.own}`), list);

  const at = data.original.findIndex((block) => block.kind === "text" && textOf(block));
  $("work-translator").replaceChildren(
    el("h4", "", "It turned this"), quote(textOf(data.original[at]), "en"),
    el("h4", "", "into this"), quote(textOf(data.translated[at]), choice.code),
  );

  const fixes = data.corrections, review = $("work-reviewer");
  review.replaceChildren(el("h4", "", fixes.length ? `${fixes.length} sent back to the translator` : "It read everything and asked for no corrections"));
  if (fixes.length) review.append(el("p", "", "The first reason:"), quote(fixes[0].problem, "en"));
  if (data.check.length) review.append(el("p", "", `Listed for a person to check: ${data.check.length}.`), quote(data.check[0].reason.replace(/^reviewer: /, ""), "en"));
}

/* ---------- Translating a file ---------- */

const flowerSvg = $("progress-flower");
stem(flowerSvg, "M0,330 C14,240 -10,140 0,40", 12);
blade(flowerSvg, { from: [0, 325], to: [-185, 175], bend: -40, width: 30 });
blade(flowerSvg, { from: [0, 325], to: [190, 195], bend: 40, width: 30, shade: 1 });
const daisy = new Daisy(flowerSvg, { y: -15, size: 2.05 });
const progress = { open: 0, set(share) { this.open = share; daisy.grow(share); } };
progress.set(0);
daisy.root.classList.add("bloomer");
daisy.root.addEventListener("pointerenter", () => visit(daisy.core));
daisy.root.addEventListener("click", () => sip(daisy.core));

function open(bloom, goal) {
  bloom.goal = goal;
  if (calm) return bloom.set(goal);
  if (bloom.moving) return;
  bloom.moving = true;
  let last = performance.now();
  const step = (now) => {
    const rest = bloom.goal - bloom.open;
    const share = 1 - Math.exp(-Math.max(0, now - last) / 420); // the same speed on every screen
    last = now;
    bloom.set(Math.abs(rest) < 0.002 ? bloom.goal : bloom.open + rest * share);
    if (bloom.open !== bloom.goal) requestAnimationFrame(step);
    else bloom.moving = false;
  };
  requestAnimationFrame(step);
}

const status = $("status");
const file = $("file"), drop = $("drop");
function clearError() {
  if (!status.classList.contains("bad")) return;
  status.classList.remove("bad");
  status.textContent = "Press Translate to try again.";
}
$("key").addEventListener("input", clearError);
const samples = document.querySelectorAll("[data-sample]");
function showFile() {
  if (!file.files.length) return;
  clearError();
  samples.forEach((b) => b.setAttribute("aria-pressed", b.dataset.sample === file.files[0].name));
  $("file-name").textContent = file.files[0].name;
  $("file-hint").textContent = "Choose another file";
}
file.addEventListener("change", showFile);

// A sample is put into the form like any other file. The agents translate it live.
for (const button of samples)
  button.addEventListener("click", async () => {
    try {
      const reply = await fetch(`samples/${button.dataset.sample}`);
      if (!reply.ok) throw new Error();
      const chosen = new DataTransfer();
      chosen.items.add(new File([await reply.blob()], button.dataset.sample));
      file.files = chosen.files;
      showFile();
      if (!$("start").disabled) status.textContent = "Now choose a language and press Translate.";
    } catch {
      status.textContent = "This sample could not be loaded. Please try again.";
      status.classList.add("bad");
    }
  });
for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (e) => { e.preventDefault(); drop.classList.add("over"); });
for (const name of ["dragleave", "drop"]) drop.addEventListener(name, () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  if (e.dataTransfer.files.length) { file.files = e.dataTransfer.files; showFile(); }
});

fetch("api/info").then((r) => (r.ok ? r.json() : Promise.reject())).then((info) => {
  for (const language of info.languages) $("target").append(new Option(language));
  $("key-box").hidden = !info.limited;
  $("file-hint").textContent = info.limited
    ? `or choose a file, in English, up to ${info.free_paragraphs} paragraphs`
    : "or choose a file, in English";
}).catch(() => {
  status.textContent = "The translator is not running right now. The example above still works.";
  $("start").disabled = true;
});

function fail(message) {
  status.textContent = message;
  status.classList.add("bad");
  $("start").disabled = false;
  open(progress, 0);
}

function progressText(job) {
  if (job.state === "waiting") return "Waiting for the document before yours.";
  if (job.engine === "offline") return `Offline model: ${job.done} of ${job.total} paragraphs.`;
  if (!job.total) return "The glossary agent is reading your document.";
  if (job.stage === "reviewed") return `The reviewer has checked ${job.done} of ${job.total} paragraphs.`;
  if (job.done === job.total) return "Translated. The reviewer is reading it now.";
  return `The translator has finished ${job.done} of ${job.total} paragraphs.`;
}

function petalsFor(job) {
  if (!job.total) return 0.05;
  const part = job.done / job.total;
  if (job.engine === "offline") return 0.1 + part * 0.9;
  return job.stage === "reviewed" ? 0.6 + part * 0.4 : 0.1 + part * 0.5;
}

function showResult(id, job, language) {
  const r = job.result, notes = [];
  if (job.engine === "offline") notes.push("The free AI limits are used up, so a small offline model translated this without the agents. Expect plainer wording.");
  if (r.corrections.length) notes.push(`The reviewer had ${r.corrections.length} paragraph${r.corrections.length > 1 ? "s" : ""} corrected.`);
  if (r.untranslated.length) notes.push(`${r.untranslated.length} could not be translated and are still in English.`);
  if (r.check.length) notes.push(`Please check ${r.check.length}: ${r.check.map((c) => c.reason.replace(/^reviewer: |\.+$/g, "")).join("; ")}.`);
  if (r.review_stopped) notes.push("The review stopped early because a limit was reached.");
  $("result-title").textContent = `Your document in ${language}`;
  $("result-note").textContent = notes.join(" ");
  $("download").href = `api/jobs/${id}/file`;
  $("result").hidden = false;
  showComparison($("result-view"), r, language, "");
  $("result").scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "start" });
}

const wait = (ms) => new Promise((done) => setTimeout(done, ms));

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const language = $("target").value;
  const body = new FormData();
  body.append("file", file.files[0]);
  body.append("target", language);
  body.append("key", $("key").value);
  $("start").disabled = true;
  $("result").hidden = true;
  status.classList.remove("bad");
  status.textContent = "Uploading your document.";
  open(progress, 0);
  visit(daisy.core);
  status.parentElement.scrollIntoView({ behavior: calm ? "auto" : "smooth", block: "center" });
  try {
    const reply = await fetch("api/jobs", { method: "POST", body });
    const answer = await reply.json();
    if (reply.status === 413 && !$("key").value) $("key-box").open = true;
    if (!reply.ok) return fail(typeof answer.detail === "string" ? answer.detail : "This file could not be uploaded.");
    for (;;) {
      await wait(1500);
      const check = await fetch(`api/jobs/${answer.id}`);
      if (!check.ok) return fail("This translation is no longer available. Please start again.");
      const job = await check.json();
      if (job.state === "failed") return fail(job.error);
      if (job.state === "done") {
        open(progress, 1);
        sip(daisy.core);
        status.textContent = "Your document is ready.";
        $("start").disabled = false;
        await wait(calm ? 0 : 2200); // let the last petals open before moving on
        return showResult(answer.id, job, language);
      }
      status.textContent = progressText(job);
      open(progress, petalsFor(job));
    }
  } catch {
    fail("The connection was lost. Please try again.");
  }
});

// The hero keeps the English word until a visitor picks a language.
chooseLanguage(EXAMPLES[0]).then(() => {});
document.querySelectorAll(".hero [data-languages] button").forEach((b) => b.setAttribute("aria-pressed", "false"));
word.firstElementChild.textContent = "TRANSLATE";
word.lang = "en";
fitWord();
