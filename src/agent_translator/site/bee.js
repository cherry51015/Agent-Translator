// One honey bee for the whole page. It flies to the flower you point at and dips in when you click.
import { make } from "./flowers.js?v=2";

const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const SIZE = 76;

const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
svg.setAttribute("viewBox", "-40 -40 80 80");
svg.setAttribute("class", "bee");
svg.setAttribute("aria-hidden", "true");
const wings = [];
for (const [x, angle, length] of [[2, 28, 27], [-3, 62, 21]])
  for (const side of [-1, 1]) {
    const hinge = make("g", { transform: `translate(${x} ${side * 7})` }, svg);
    const wing = make("ellipse", { cx: 0, cy: (side * length) / 1.9, rx: 7.5, ry: length / 1.8, fill: "#fdf8ec", "fill-opacity": 0.78, stroke: "#5b4a24", "stroke-width": 0.8 }, hinge);
    wings.push({ wing, side, angle });
  }
const clip = make("clipPath", { id: "bee-body" }, svg);
make("ellipse", { cx: -11, cy: 0, rx: 17, ry: 10.5 }, clip);
make("ellipse", { cx: -11, cy: 0, rx: 17, ry: 10.5, fill: "#e0a52f", stroke: "#3a2a10", "stroke-width": 1.2 }, svg);
const stripes = make("g", { "clip-path": "url(#bee-body)" }, svg);
for (const x of [-25, -17, -9]) make("rect", { x, y: -12, width: 4.4, height: 24, fill: "#3a2a10" }, stripes);
make("circle", { cx: 9, cy: 0, r: 9.5, fill: "#b9822a", stroke: "#3a2a10", "stroke-width": 1 }, svg);
for (let i = 0; i < 22; i++) {
  const a = (i / 22) * Math.PI * 2;
  make("path", { d: `M${9 + Math.cos(a) * 7},${Math.sin(a) * 7} L${9 + Math.cos(a) * 11.5},${Math.sin(a) * 11.5}`, stroke: "#e8c170", "stroke-width": 1.1 }, svg);
}
make("circle", { cx: 21, cy: 0, r: 6.6, fill: "#3a2a10" }, svg);
for (const side of [-1, 1]) {
  make("circle", { cx: 23, cy: side * 4, r: 2.1, fill: "#8d7446" }, svg);
  make("path", { d: `M25,${side * 3} Q32,${side * 4} 34,${side * 10}`, fill: "none", stroke: "#3a2a10", "stroke-width": 1.3, "stroke-linecap": "round" }, svg);
}
const sky = document.createElement("div"); // cuts off whatever flies past the edge of the page
sky.className = "sky";
sky.append(svg);
document.body.append(sky);

const at = { x: -100, y: 200, vx: 0, vy: 0, turn: 0 };
let target = null, dip = 0, running = false, last = 0;

// The bee lives in page coordinates, so it scrolls along with its flower.
function centre(node) {
  const box = node.getBoundingClientRect();
  return { x: box.left + box.width / 2 + scrollX, y: box.top + box.height / 2 + scrollY };
}

function draw() {
  svg.style.transform = `translate(${(at.x - SIZE / 2).toFixed(1)}px, ${(at.y - SIZE / 2).toFixed(1)}px) rotate(${at.turn.toFixed(1)}deg)`;
}

draw(); // waits outside the page until the first visit

function step(now) {
  const dt = Math.min(0.04, (now - last) / 1000 || 0.016);
  last = now;
  if (!target?.isConnected) { running = false; return; }
  const goal = centre(target), seconds = now / 1000;
  dip = Math.max(0, dip - dt * 0.8);
  const hover = 1 - Math.min(1, dip * 2);
  goal.x += (Math.sin(seconds * 1.7) * 22 + 6) * hover;
  goal.y += (Math.sin(seconds * 3.4) * 9 - 14) * hover;
  at.vx += ((goal.x - at.x) * 26 - at.vx * 8.5) * dt;
  at.vy += ((goal.y - at.y) * 26 - at.vy * 8.5) * dt;
  at.x += at.vx * dt;
  at.y += at.vy * dt;
  const speed = Math.hypot(at.vx, at.vy);
  if (speed > 25) {
    const wanted = (Math.atan2(at.vy, at.vx) * 180) / Math.PI;
    at.turn += ((((wanted - at.turn) % 360) + 540) % 360 - 180) * Math.min(1, dt * 7);
  }
  const beat = Math.sin(now / 13) * 20;
  for (const { wing, side, angle } of wings) wing.setAttribute("transform", `rotate(${side * (angle + beat)})`);
  draw();
  const box = svg.getBoundingClientRect();
  if (box.bottom < -300 || box.top > innerHeight + 300) { running = false; return; } // rest while out of sight
  requestAnimationFrame(step);
}

export function visit(node) {
  target = node;
  if (calm) {
    Object.assign(at, centre(node), { turn: -20 });
    at.y -= 14;
    for (const { wing, side, angle } of wings) wing.setAttribute("transform", `rotate(${side * angle})`);
    return draw();
  }
  // Coming from another part of the page, it enters from just outside the window.
  if (at.y < scrollY - 80 || at.y > scrollY + innerHeight + 80 || at.x < 0) {
    const goal = centre(node);
    at.x = goal.x < innerWidth / 2 ? -60 : innerWidth + 20;
    at.y = goal.y - 160;
    at.vx = at.vy = 0;
  }
  if (!running) {
    running = true;
    last = performance.now();
    requestAnimationFrame(step);
  }
}

export function sip(node) {
  visit(node);
  dip = 1.4;
  if (calm) return;
  const { x, y } = centre(node);
  for (let i = 0; i < 14; i++) {
    const grain = document.createElement("i");
    grain.className = "pollen";
    grain.style.left = `${x}px`;
    grain.style.top = `${y}px`;
    sky.append(grain);
    const a = Math.random() * Math.PI * 2, r = 45 + Math.random() * 75;
    grain.animate(
      [{ transform: "translate(0,0)", opacity: 1 }, { transform: `translate(${Math.cos(a) * r}px, ${Math.sin(a) * r + 30}px)`, opacity: 0 }],
      { duration: 900 + Math.random() * 700, easing: "cubic-bezier(.15,.7,.4,1)" },
    ).onfinish = () => grain.remove();
  }
}
addEventListener("scroll", () => { if (target && !calm && !running) visit(target); }, { passive: true });
