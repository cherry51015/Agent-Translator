// Every flower is drawn here, not loaded as a picture, so that its petals can open.
// Each kind has the same parts: set(0 to 1) opens it, lean() tilts it, core is where the bee lands.
const NS = "http://www.w3.org/2000/svg";
let count = 0;

export function make(tag, attributes = {}, parent) {
  const node = document.createElementNS(NS, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (parent) parent.append(node);
  return node;
}

const mix = (a, b, t) => a + (b - a) * t;
const clamp = (v) => Math.min(1, Math.max(0, v));
const ease = (t) => t * t * (3 - 2 * t);

// One petal, 100 units long, standing on (0, 0). x scales the curve, so veins follow the outline.
function petalCurve(x) {
  return `C${x * 0.55},-10 ${x * 1.2},-42 ${x * 0.82},-68 C${x * 0.6},-83 ${x * 0.16},-92 0,-100`;
}
function petalOutline(w) {
  return `M0,0 ${petalCurve(w)} C${-w * 0.16},-92 ${-w * 0.6},-83 ${-w * 0.82},-68 C${-w * 1.2},-42 ${-w * 0.55},-10 0,0Z`;
}

function gradient(svg, stops) {
  const id = `flower-${count++}`;
  const g = make("linearGradient", { id, x1: 0, y1: 1, x2: 0, y2: 0 }, svg);
  for (const [offset, color] of stops) make("stop", { offset, "stop-color": color }, g);
  return `url(#${id})`;
}

export function stem(parent, d, width = 11, color = "#1b3427") {
  make("path", { d, fill: "none", stroke: color, "stroke-width": width, "stroke-linecap": "round" }, parent);
  make("path", { d, fill: "none", stroke: "#6d8a69", "stroke-width": width * 0.25, "stroke-opacity": 0.6, transform: `translate(${-width * 0.2} 0)` }, parent);
}

class Flower {
  constructor(parent, { x = 0, y = 0, size = 1, tilt = 0 } = {}) {
    this.svg = parent.ownerSVGElement || parent;
    this.root = make("g", { transform: `translate(${x} ${y}) rotate(${tilt}) scale(${size})` }, parent);
    this.sway = make("g", {}, this.root);
    this.open = 0;
  }
  lean(degrees) {
    this.sway.setAttribute("transform", `rotate(${degrees.toFixed(2)})`);
  }
}

function petal(parent, w, fill, ink, veins = 5) {
  const g = make("g", {}, parent);
  make("path", { d: petalOutline(w), fill, stroke: ink, "stroke-width": 0.8, "stroke-opacity": 0.6 }, g);
  for (let i = 0; i < veins; i++) {
    const v = ((i + 1) / (veins + 1)) * 2 - 1;
    make("path", { d: `M0,0 ${petalCurve(w * v)}`, fill: "none", stroke: ink, "stroke-width": 0.5, "stroke-opacity": 0.38 }, g);
  }
  return g;
}

// A daisy seen from the front. grow(share) adds the petals one after another.
export class Daisy extends Flower {
  constructor(parent, options) {
    super(parent, options);
    const fills = [
      gradient(this.svg, [[0, "#d9cfb4"], [0.5, "#f3ead6"], [1, "#e9dcc0"]]),
      gradient(this.svg, [[0, "#e6dcc3"], [0.5, "#fffaf0"], [1, "#f6ecd8"]]),
    ];
    this.petals = [];
    for (const layer of [0, 1])
      for (let i = 0; i < 14; i++) {
        const angle = ((i + layer / 2) / 14) * 360 + Math.sin(i * 9 + layer) * 3;
        this.petals.push({ g: petal(this.sway, 13.5, fills[layer], "#7d7048", 3), angle, layer });
      }
    this.core = make("g", {}, this.sway);
    make("circle", { r: 25, fill: "#d9a93c", stroke: "#94691a", "stroke-width": 1 }, this.core);
    for (let i = 1; i < 90; i++) {
      const a = i * 2.39996, r = Math.sqrt(i) * 2.52;
      make("circle", { cx: Math.cos(a) * r, cy: Math.sin(a) * r, r: 1.5 - i / 190, fill: i < 36 ? "#a97c22" : "#f0cb68" }, this.core);
    }
    this.set(0);
  }
  #place(p, t) {
    const length = mix(0.3, p.layer ? 0.95 : 1, t);
    p.g.setAttribute("transform", `rotate(${(p.angle - (1 - t) * 24).toFixed(2)}) scale(${mix(0.5, 1, t).toFixed(3)} ${length.toFixed(3)})`);
  }
  set(open) {
    this.open = open;
    this.petals.forEach((p) => this.#place(p, ease(clamp(open * 1.15 - p.layer * 0.15))));
  }
  grow(share) {
    this.open = share;
    const order = [...this.petals].sort((a, b) => a.angle - b.angle);
    order.forEach((p, i) => {
      const t = ease(clamp(share * order.length - i));
      p.g.setAttribute("opacity", mix(0.2, 1, t).toFixed(2)); // petals still to come stay faint
      this.#place(p, mix(0.8, 1, t));
    });
  }
}

// An anemone: a few wide lilac petals around a dark middle.
export class Anemone extends Flower {
  constructor(parent, options) {
    super(parent, options);
    const fills = [
      gradient(this.svg, [[0, "#4f3569"], [0.32, "#a98cc6"], [1, "#c3a9dd"]]),
      gradient(this.svg, [[0, "#5d4179"], [0.32, "#c4a8e0"], [1, "#e2d2f0"]]),
    ];
    this.petals = [];
    for (const layer of [0, 1])
      for (let i = 0; i < 6; i++) {
        const angle = ((i + layer / 2) / 6) * 360 + Math.sin(i * 5 + layer * 3) * 5;
        this.petals.push({ g: petal(this.sway, 38, fills[layer], "#4f3569", 9), angle, layer });
      }
    this.core = make("g", {}, this.sway);
    for (let i = 0; i < 40; i++) {
      const a = (i / 40) * Math.PI * 2, r = 25 + Math.sin(i * 7) * 5, x = Math.cos(a) * r, y = Math.sin(a) * r;
      make("path", { d: `M0,0 L${x},${y}`, stroke: "#2b1b3d", "stroke-width": 0.7 }, this.core);
      make("circle", { cx: x, cy: y, r: 2.1, fill: "#2b1b3d" }, this.core);
    }
    make("circle", { r: 13, fill: "#2b1b3d" }, this.core);
    for (let i = 1; i < 26; i++) {
      const a = i * 2.39996, r = Math.sqrt(i) * 2.2;
      make("circle", { cx: Math.cos(a) * r, cy: Math.sin(a) * r, r: 0.9, fill: "#8a6da8" }, this.core);
    }
    this.set(0);
  }
  set(open) {
    this.open = open;
    for (const p of this.petals) {
      const t = ease(clamp(open * 1.2 - p.layer * 0.2));
      p.g.setAttribute("transform", `rotate(${(p.angle + (1 - t) * 30).toFixed(2)}) scale(${mix(0.55, 1, t).toFixed(3)} ${mix(0.42, p.layer ? 0.88 : 1, t).toFixed(3)})`);
    }
  }
}

// A sprig of lavender: many small flowers on one stem, opening from the bottom up.
export class Lavender extends Flower {
  constructor(parent, options) {
    super(parent, options);
    make("path", { d: "M0,120 C3,70 -3,10 0,-92", fill: "none", stroke: "#54704f", "stroke-width": 3.4 }, this.sway);
    this.core = make("circle", { cy: -28, r: 4, fill: "none" }, this.sway);
    this.florets = [];
    for (let row = 9; row >= 0; row--) { // from the top, so lower flowers overlap higher ones
      const y = 52 - row * 15.5, reach = row < 2 ? 21 + row * 4 : 28 - row * 2;
      for (const i of [-2, 2, -1, 1, 0]) {
        const g = make("g", {}, this.sway);
        const light = (row + i + 2) % 2;
        make("ellipse", { cx: 0, cy: -5, rx: 4.6, ry: 9, fill: "#6a4a8c", stroke: "#3f2a57", "stroke-width": 0.5 }, g);
        const face = make("g", { transform: "translate(0 -14)" }, g);
        for (let k = 0; k < 5; k++)
          make("ellipse", { cx: 0, cy: -5, rx: 3.6, ry: 5.6, fill: light ? "#cbb3e8" : "#b79ad6", stroke: "#5d4179", "stroke-width": 0.5, transform: `rotate(${k * 72})` }, face);
        make("circle", { r: 1.7, fill: "#f0dfa6" }, face);
        this.florets.push({ g, face, x: i * reach * 0.36, y: y + Math.abs(i) * 4 + Math.sin(row * 5 + i * 3) * 2.5, turn: i * 25 + Math.sin(row * 7 + i) * 9, size: 1.08 - row * 0.045, row });
      }
    }
    this.set(0);
  }
  set(open) {
    this.open = open;
    for (const f of this.florets) {
      const t = ease(clamp(open * 1.9 - f.row * 0.09));
      f.g.setAttribute("transform", `translate(${f.x.toFixed(1)} ${f.y.toFixed(1)}) rotate(${f.turn}) scale(${(mix(0.8, 1.15, t) * f.size).toFixed(3)})`);
      f.face.setAttribute("transform", `translate(0 -14) scale(${mix(0.18, 1, t).toFixed(3)})`);
    }
  }
}

// A long leaf from its foot to its tip.
export function blade(parent, { from, to, width = 26, bend = 40, shade = 0 }) {
  const [x1, y1] = from, [x2, y2] = to;
  const mx = (x1 + x2) / 2 + bend, my = (y1 + y2) / 2;
  const g = make("g", {}, parent);
  make("path", {
    d: `M${x1},${y1} Q${mx - width},${my} ${x2},${y2} Q${mx + width},${my} ${x1},${y1}Z`,
    fill: ["#3d5b47", "#2c4a39"][shade], stroke: "#162b20", "stroke-width": 1,
  }, g);
  make("path", { d: `M${x1},${y1} Q${mx},${my} ${x2},${y2}`, fill: "none", stroke: "#a9bc9d", "stroke-width": 1, "stroke-opacity": 0.55 }, g);
}
