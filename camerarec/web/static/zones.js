"use strict";
// Zones: areas and lines drawn on the live picture. Loaded after app.js.

let draft = null;     // the zone being made or changed; its points go from 0 to 1
let held = null;      // while drawing: {corner} being moved, or {from} of a new shape
let zonesKey = "";
let eventsKey = "";
let watchableKey = "";
const surface = $("zone-canvas");

const WHEN = {
  area: [["in", "enters"], ["out", "leaves"], ["both", "enters or leaves"]],
  line: [["both", "crosses, either way"], ["in", "crosses with the arrow (in)"], ["out", "crosses against the arrow (out)"]],
};
const HAPPENED = {
  area: { in: "entered", out: "left" },
  line: { in: "went in", out: "went out" },
};

function svg(tag, attributes) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  return element;
}

function shape(points, width, height) {
  const at = points.map(([x, y]) => [x * width, y * height]);
  if (at.length > 2) return svg("polygon", { class: "shape", points: at.join(" ") });
  // The line, and an arrow from its middle towards "in".
  const [[ax, ay], [bx, by]] = at;
  const long = Math.hypot(bx - ax, by - ay) || 1;
  const [ux, uy] = [(bx - ax) / long, (by - ay) / long];
  const [mx, my] = [(ax + bx) / 2, (ay + by) / 2];
  const size = width / 12;
  const [tx, ty] = [mx - uy * size, my + ux * size];
  const wing = (side) => `${tx + (uy + side * ux) * size * 0.35} ${ty + (-ux + side * uy) * size * 0.35}`;
  return svg("path", {
    class: "shape", style: "fill:none",
    d: `M${ax} ${ay}L${bx} ${by}M${mx} ${my}L${tx} ${ty}M${wing(1)}L${tx} ${ty}L${wing(-1)}`,
  });
}

// ---- Drawing ----

// The drawing has the size of the picture, so both are fitted in the same way.
const pictureSize = () => [$("live").naturalWidth || 960, $("live").naturalHeight || 720];

function drawZone() {
  surface.toggleAttribute("hidden", !draft);
  if (!draft) return;
  const [width, height] = pictureSize();
  surface.setAttribute("viewBox", `0 0 ${width} ${height}`);
  surface.replaceChildren();
  if (draft.points.length) {
    surface.append(shape(draft.points, width, height));
    for (const [x, y] of draft.points) surface.append(svg("circle", { cx: x * width, cy: y * height, r: width / 90 }));
  }
  $("zone-save").disabled = !draft.points.length;
  const area = draft.kind === "area";
  $("zone-hint").textContent = !draft.points.length
    ? `Drag on the camera to draw ${area ? "a box" : "a line"}.`
    : area ? "Drag the corners to fit the place, or drag elsewhere to draw it again."
      : "The arrow points to what counts as in. Drag the ends to move it, or draw it the other way to turn the arrow.";
}

function zonePoint(event) {
  const [width, height] = pictureSize();
  const { x, y } = new DOMPoint(event.clientX, event.clientY).matrixTransform(surface.getScreenCTM().inverse());
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return [clamp(x / width), clamp(y / height)];
}

surface.onpointerdown = (event) => {
  if (!draft) return;
  const [x, y] = zonePoint(event);
  const area = surface.getBoundingClientRect();
  const away = draft.points.map(([px, py]) => Math.hypot((px - x) * area.width, (py - y) * area.height));
  const nearest = away.indexOf(Math.min(...away));
  held = away[nearest] < 22 ? { corner: nearest } : { from: [x, y] };
  held.before = draft.points;
  surface.setPointerCapture(event.pointerId);
};
surface.onpointermove = (event) => {
  if (!held || !draft) return;
  const [x, y] = zonePoint(event);
  if (held.from) {
    const [fx, fy] = held.from;
    draft.points = draft.kind === "line" ? [[fx, fy], [x, y]] : [[fx, fy], [x, fy], [x, y], [fx, y]];
  } else {
    draft.points = draft.points.map((p, n) => (n === held.corner ? [x, y] : p));
  }
  drawZone();
};
surface.onpointerup = (event) => {
  if (!held || !draft) return;
  const [x, y] = zonePoint(event);
  // A click, or a shape too thin to use, leaves things as they were.
  if (held.from) {
    const [w, h] = [Math.abs(x - held.from[0]), Math.abs(y - held.from[1])];
    if (draft.kind === "line" ? Math.hypot(w, h) < 0.05 : w < 0.03 || h < 0.04) draft.points = held.before;
  }
  held = null;
  drawZone();
};
surface.onpointercancel = () => {
  if (held && draft) draft.points = held.before;
  held = null;
  drawZone();
};

// ---- The form ----

async function openZone(zone) {
  const isNew = !zone.name;
  // Asked each time, as an object may have been trained since.
  const names = await api("GET", "/api/watchable");
  if (watchableKey !== names.join()) {
    watchableKey = names.join();
    $("zone-label").replaceChildren(...names.map((n) => new Option(n)));
  }
  held = null;
  draft = { ...zone, isNew };
  eventsKey = "";
  $("zone-title").textContent = isNew ? `New ${zone.kind}` : zone.name;
  $("zone-name").value = zone.name;
  $("zone-name").parentElement.hidden = !isNew;
  $("zone-name").placeholder = zone.kind === "area" ? "desk" : "door";
  if (!names.includes(zone.label)) { // an object that was removed
    $("zone-label").add(new Option(zone.label));
    watchableKey = "";
  }
  $("zone-label").value = zone.label;
  $("zone-when").replaceChildren(...WHEN[zone.kind].map(([value, text]) => new Option(text, value)));
  $("zone-when").value = zone.when;
  $("zone-action").replaceChildren(actionPicker(zone.action, "the zone"));
  $("zone-delete").hidden = $("zone-history").hidden = isNew;
  zonesKey = "";
  drawZone();
  if (status) showZones();
}

function closeZone() {
  draft = held = null;
  zonesKey = "";
  drawZone();
  if (status) showZones();
}

function newZone(kind) {
  act(() => openZone({
    name: "", kind, points: [], label: "person", when: WHEN[kind][0][0], action: { kind: "none", value: "" },
  }));
}

function zoneState(zone) {
  if (!zone.watching) {
    return status.camera.paused || status.camera.error ? "Camera off" : `Not looking for ${zone.label}`;
  }
  return zone.kind === "area" ? `${zone.inside} inside now` : `${zone.in} in, ${zone.out} out today`;
}

function zoneTile(zone) {
  const map = svg("svg", { class: "map", viewBox: "0 -12.5 100 100" });
  map.append(shape(zone.points, 100, 75));
  const open = draft?.name === zone.name;
  return tile(zone.name, zoneState(zone), map, open, () => (open ? closeZone() : act(() => openZone(zone))));
}

function showZones() {
  const off = Boolean(status.camera.error) || status.camera.paused;
  $("zone-start").hidden = Boolean(draft);
  $("zone-form").hidden = !draft;
  $("new-area").disabled = $("new-line").disabled = off;
  if (mode !== "zone") return;
  const key = JSON.stringify([draft?.name, status.zones, off]);
  if (key !== zonesKey) { // so a tile is not replaced while it is being clicked
    zonesKey = key;
    $("zones").replaceChildren(...status.zones.map(zoneTile));
  }
  const zone = draft && !draft.isNew && status.zones.find((z) => z.name === draft.name);
  if (!zone) return;
  const events = JSON.stringify([zone.recent, zone.in, zone.out]);
  if (events === eventsKey) return;
  eventsKey = events;
  $("zone-clear").disabled = !zone.recent.length;
  const today = new Date().toDateString();
  const rows = zone.recent.map(({ at, label, what }) => {
    const row = document.createElement("li");
    const text = document.createElement("span");
    text.textContent = `${label} ${HAPPENED[zone.kind][what]}`;
    const time = document.createElement("time");
    const when = new Date(at);
    time.dateTime = at;
    time.textContent = (when.toDateString() === today ? "" : `${when.toLocaleDateString()} `) + when.toLocaleTimeString();
    row.append(text, time);
    return row;
  });
  const total = document.createElement("li");
  total.textContent = rows.length
    ? `Today: ${zone.in} ${HAPPENED[zone.kind].in}, ${zone.out} ${HAPPENED[zone.kind].out}` : "Nothing yet.";
  $("zone-events").replaceChildren(total, ...rows);
}

$("new-area").onclick = () => newZone("area");
$("new-line").onclick = () => newZone("line");
$("zone-close").onclick = closeZone;
$("zone-form").onsubmit = (event) => {
  event.preventDefault();
  if (!draft?.points.length) return toast("Draw the zone on the camera first");
  const name = draft.isNew ? $("zone-name").value.trim().toLowerCase().replace(/\s+/g, " ") : draft.name;
  if (!name) return toast("Give the zone a name first");
  const zone = {
    name, kind: draft.kind, points: draft.points, label: $("zone-label").value, when: $("zone-when").value,
    action: $("zone-action").firstElementChild.read(), replace: !draft.isNew,
  };
  act(async () => {
    await api("POST", "/api/zones", zone);
    closeZone();
  });
};
$("zone-delete").onclick = () => {
  const { name } = draft;
  if (!confirm(`Delete the zone "${name}" and its history? This cannot be undone.`)) return;
  act(async () => {
    await api("DELETE", "/api/zones", { name });
    closeZone();
  });
};
$("zone-clear").onclick = () => {
  const { name } = draft;
  if (confirm(`Clear everything that happened in "${name}"? This cannot be undone.`)) {
    act(() => api("DELETE", "/api/zones/history", { name }));
  }
};
$("add-object").addEventListener("click", closeZone);
$("live").addEventListener("load", drawZone);
poll();
