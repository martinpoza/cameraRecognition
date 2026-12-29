"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const pen = canvas.getContext("2d");

let status = null;
let current = "";     // object whose photos and training are open, if any
let added = [];       // objects named in this session that have no photos yet
let shot = null;      // {id, image} while labelling a frozen picture
let boxes = [];       // [x1, y1, x2, y2] from 0 to 1
let drag = null;
let busy = false;
let uploads = [];     // chosen files still waiting to be labelled
let uploadTotal = 0;
let galleryKey = "";
let mode = localStorage.getItem("mode") || "command"; // open tab: object, command or zone
let kind = localStorage.getItem("kind") || "pose";    // kind of command: pose or movement
let commandsKey = "";
let objectsKey = "";
let editing = "";     // command whose action is being changed
let shown = null;     // gesture or movement in front of the camera right now

async function api(method, path, data) {
  const isFile = data instanceof Blob;
  const response = await fetch(path, {
    method,
    headers: data && !isFile ? { "Content-Type": "application/json" } : {},
    body: data && !isFile ? JSON.stringify(data) : data,
  });
  const result = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(result.error || `Something went wrong (${response.status})`);
  return result;
}

let toastTimer;
function toast(message) {
  $("toast").textContent = message;
  $("toast").hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ($("toast").hidden = true), 5000);
}

// Run one action at a time, so a double click cannot save twice.
async function act(action) {
  if (busy) return;
  busy = true;
  try { await action(); } catch (error) { toast(error.message); }
  busy = false;
  await refresh();
}

// ---- Status ----

async function refresh() {
  try {
    status = await api("GET", "/api/status");
  } catch {
    $("camera-error").textContent = "The app is not running. Start it again and reload this page.";
    $("camera-error").hidden = false;
    return;
  }
  const { camera } = status;
  $("camera-error").hidden = !camera.error || Boolean(shot);
  $("camera-off").hidden = !camera.paused || Boolean(shot);
  $("camera-error").textContent = camera.error || "";
  $("fps").textContent = camera.error || camera.paused ? "" : `${camera.fps} FPS`;
  if (!$("source").value && document.activeElement !== $("source")) $("source").value = camera.source;
  $("gesture-control").setAttribute("aria-pressed", status.gesture_control);
  showMode();
  showDetectors();
  showObject();
  showTraining();
  showCommands();
  showZones();
  await showGallery();
}

function showMode() {
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  }
  $("object-panel").hidden = mode !== "object";
  $("command-panel").hidden = mode !== "command";
  $("zone-panel").hidden = mode !== "zone";
}

function showDetectors() {
  const names = status.detectors.map((d) => d.name).join();
  if ($("detectors").dataset.names !== names) {
    $("detectors").dataset.names = names;
    $("detectors").replaceChildren(...status.detectors.map(({ name }) => {
      const button = document.createElement("button");
      button.className = "toggle";
      button.dataset.name = name;
      button.textContent = name;
      button.onclick = () => act(() =>
        api("POST", "/api/detectors", { name, on: button.getAttribute("aria-pressed") !== "true" }));
      return button;
    }));
  }
  for (const { name, on } of status.detectors) {
    document.querySelector(`#detectors [data-name="${name}"]`).setAttribute("aria-pressed", on);
  }
}

function info() {
  return status.objects.find((o) => o.name === current) || { with: 0, without: 0, model: null };
}

function showObject() {
  const names = [...new Set([...status.objects.map((o) => o.name), ...added])].sort();
  if (!names.includes(current)) current = "";
  $("object-work").hidden = !current;
  $("object-name").textContent = current;
  const counts = info();
  fillSheet("with", counts.with, 150);
  fillSheet("without", counts.without, 40);
  const key = JSON.stringify([current, names, status.objects.map((o) => [o.cover, o.with, Boolean(o.model)]),
    status.training_active && [status.training.object, status.training.percent]]);
  if (key !== objectsKey) {
    objectsKey = key;
    $("objects").replaceChildren(...names.map(objectTile));
  }
  $("upload").disabled = !current;
  $("take").disabled = !current || Boolean(status.camera.error) || status.camera.paused;
}

function fillSheet(kind, taken, goal) {
  $(`${kind}-count`).textContent = `${taken} of ${goal}`;
  const sheet = $(`${kind}-sheet`);
  while (sheet.children.length < goal) sheet.append(document.createElement("i"));
  [...sheet.children].forEach((frame, n) => frame.classList.toggle("taken", n < taken));
}

function tile(name, detail, picture, pressed, onclick) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "pose";
  button.setAttribute("aria-pressed", pressed);
  const title = document.createElement("strong");
  title.textContent = name;
  const small = document.createElement("small");
  small.textContent = detail;
  button.append(picture, title, small);
  button.onclick = onclick;
  return button;
}

function objectTile(name) {
  const object = status.objects.find((o) => o.name === name);
  const crop = document.createElement("span");
  crop.className = "crop";
  if (object?.cover) {
    // A square around the object's box, as big as the photo allows.
    const { photo, box: [x1, y1, x2, y2] } = object.cover;
    const image = new Image();
    image.onload = () => {
      const { naturalWidth: W, naturalHeight: H } = image;
      const side = Math.min(W, H, 1.15 * Math.max((x2 - x1) * W, (y2 - y1) * H));
      const at = (from, to, size) => {
        const start = Math.min(size - side, Math.max(0, ((from + to) * size - side) / 2));
        return size > side ? (100 * start) / (size - side) : 0;
      };
      crop.style.backgroundImage = `url("${image.src}")`;
      crop.style.backgroundSize = `${(100 * W) / side}% ${(100 * H) / side}%`;
      crop.style.backgroundPosition = `${at(x1, x2, W)}% ${at(y1, y2, H)}%`;
    };
    image.src = `/photos/${name}/${photo}.jpg`;
  }
  const training = status.training_active && status.training.object === name;
  const detail = training ? `Training ${status.training.percent ?? 0}%` : object?.model ? "Trained" : `${object?.with || 0} photos`;
  return tile(name, detail, crop, name === current, () => { choose(name === current ? "" : name); refresh(); });
}

function showTraining() {
  const job = status.training;
  const active = status.training_active;
  const counts = info();
  const missing = status.min_photos - counts.with;
  $("train").hidden = active;
  $("remove-object").disabled = active;
  $("train").disabled = !current || missing > 0;
  $("train").textContent = !current ? "Train" : counts.model ? `Train ${current} again` : `Train ${current}`;
  const mine = active && job.object === current; // the tile tells about the others
  $("train-cancel").hidden = !mine;
  $("train-bar").hidden = $("train-percent").hidden = !mine;
  // Trainings started before percentages were reported only give their round.
  const percent = job.percent ?? Math.min(99, Math.floor((100 * (job.epoch || 0)) / (job.epochs || 1)));
  if (active) {
    $("train-bar").value = percent;
    $("train-percent").textContent = `${percent}%`;
  }
  // Also in the tab's title, to follow it from another tab.
  document.title = active ? `${percent}% trained - cameraRecognition` : "cameraRecognition";
  let text = "";
  const failed = !active && job.state === "failed" && job.object === current;
  if (!current) {
    text = $("objects").children.length ? "" : "Name the thing you want it to recognise.";
  } else if (active && !mine) {
    text = `Wait until ${job.object} is trained to train this one.`;
  } else if (active) {
    if (job.state === "training") {
      const left = job.seconds_left < 60 ? "less than a minute" : `about ${Math.ceil(job.seconds_left / 60)} min`;
      text = `Training ${job.object}: round ${job.epoch} of ${job.epochs}, ${left} left. Keep the laptop plugged in and open.`;
    } else {
      text = job.state === "testing" ? "Testing on photos it has not seen…" : "Preparing the photos…";
    }
  } else if (failed) {
    text = `Training failed: ${job.error}`;
  } else if (missing > 0) {
    text = `Take ${missing} more photos with the ${current} to unlock this. 150 gives much better results.`;
  } else if (counts.model) {
    const m = counts.model;
    text = `Last trained ${m.trained_at}. In test photos it had not seen, it found ${m.found} of ${m.total}, ` +
      `with ${m.false_alarms} false alarms.`;
  } else if (counts.without === 0) {
    text = "Add some photos without the object too, or it may see it everywhere.";
  }
  $("train-text").textContent = text;
  $("train-text").classList.toggle("bad", failed);
}

async function showGallery() {
  if (mode !== "object" || !$("gallery").open) return; // load photos only when asked for
  const counts = info();
  const key = `${current}/${counts.with}/${counts.without}`;
  if (key === galleryKey) return;
  galleryKey = key;
  const name = current;
  const photos = name ? await api("GET", `/api/photos/${name}`) : [];
  if (name !== current) return;
  if (!photos.length) {
    $("photos").textContent = "No photos yet.";
    return;
  }
  $("photos").replaceChildren(...photos.map((photo) => {
    const card = document.createElement("div");
    card.className = "photo";
    const image = new Image();
    image.loading = "lazy";
    image.src = `/photos/${name}/${photo.name}.jpg`;
    image.alt = photo.boxes.length ? `Photo with ${name}` : `Photo without ${name}`;
    const marks = photo.boxes.map(([x1, y1, x2, y2]) => {
      const mark = document.createElement("i");
      mark.style.cssText = `left:${x1 * 100}%;top:${y1 * 100}%;width:${(x2 - x1) * 100}%;height:${(y2 - y1) * 100}%`;
      return mark;
    });
    const remove = document.createElement("button");
    remove.textContent = "Delete";
    remove.onclick = () => {
      if (confirm("Delete this photo? This cannot be undone.")) {
        act(() => api("DELETE", `/api/photos/${name}/${photo.name}`));
      }
    };
    card.append(image, ...marks, remove);
    return card;
  }));
}

// ---- Labelling ----

function setLabelling(on) {
  $("live").hidden = on;
  canvas.hidden = !on;
  $("live-tools").hidden = on;
  $("message").hidden = $("count").hidden = true;
  $("label-tools").hidden = !on;
  if (!on) { shot = null; boxes = []; drag = null; uploads = []; }
}

async function takePhoto() {
  const { id } = await api("POST", "/api/snapshot", {});
  uploadTotal = 0;
  await label(id);
}

// Show the next chosen file, passing over any that cannot be read.
async function nextUpload() {
  const problems = [];
  let shown = false;
  while (uploads.length && !shown) {
    const file = uploads.shift();
    try {
      await label((await api("POST", "/api/upload", file)).id);
      shown = true;
    } catch (error) {
      problems.push(`${file.name}: ${error.message}`);
    }
  }
  if (!shown) setLabelling(false);
  if (problems.length > 1) toast(`${problems.length} files were skipped. ${problems[0]}`);
  else if (problems.length) toast(problems[0]);
}

async function label(id) {
  const image = new Image();
  image.src = `/api/snapshot/${id}.jpg`;
  await image.decode();
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  canvas.style.width = `${Math.min(1, canvas.width / canvas.height / (4 / 3)) * 100}%`; // fit tall photos
  setLabelling(true);
  shot = { id, image };
  boxes = [];
  const position = uploadTotal ? `Photo ${uploadTotal - uploads.length} of ${uploadTotal}. ` : "";
  $("label-hint").textContent = `${position}Drag a tight box around the whole object`;
  $("cancel-text").textContent = uploadTotal ? "Skip" : "Cancel";
  $("stop-upload").hidden = !uploadTotal;
  draw();
}

async function savePhoto(chosen) {
  await api("POST", "/api/photos", { object: current, snapshot: shot.id, boxes: chosen });
  await nextUpload();
}

function draw() {
  pen.drawImage(shot.image, 0, 0);
  pen.lineWidth = Math.max(2, canvas.width / 320);
  pen.strokeStyle = "#ff6a2b";
  for (const [x1, y1, x2, y2] of drag ? [...boxes, dragBox()] : boxes) {
    pen.strokeRect(x1 * canvas.width, y1 * canvas.height, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height);
  }
  $("save").disabled = $("undo").disabled = !boxes.length;
}

function point(event) {
  const area = canvas.getBoundingClientRect();
  const clamp = (v) => Math.min(1, Math.max(0, v));
  return [clamp((event.clientX - area.left) / area.width), clamp((event.clientY - area.top) / area.height)];
}

function dragBox() {
  const [[ax, ay], [bx, by]] = [drag.from, drag.to];
  return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
}

canvas.onpointerdown = (event) => {
  canvas.setPointerCapture(event.pointerId);
  drag = { from: point(event), to: point(event) };
};
canvas.onpointermove = (event) => {
  if (drag) { drag.to = point(event); draw(); }
};
canvas.onpointerup = () => {
  if (!drag) return;
  const box = dragBox();
  drag = null;
  if (box[2] - box[0] > 0.01 && box[3] - box[1] > 0.01) boxes.push(box); // ignore stray clicks
  draw();
};
canvas.onpointercancel = () => { drag = null; draw(); };

const save = () => { if (shot && boxes.length) act(() => savePhoto(boxes)); };
const saveEmpty = () => { if (shot) act(() => savePhoto([])); };
$("take").onclick = () => act(takePhoto);
$("save").onclick = save;
$("save-empty").onclick = saveEmpty;
$("undo").onclick = () => { boxes.pop(); draw(); };
const skip = () => { if (shot) act(nextUpload); };
$("cancel").onclick = skip;
$("stop-upload").onclick = () => setLabelling(false);
$("upload").onclick = () => $("files").click();
$("files").onchange = () => {
  const files = [...$("files").files];
  $("files").value = ""; // so the same files can be chosen again
  if (!files.length) return;
  act(async () => {
    uploads = files;
    uploadTotal = files.length;
    await nextUpload();
  });
};

document.onkeydown = (event) => {
  if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.target.matches("input, select")) return;
  if (event.target.matches("summary")) return;
  if (event.key === "Escape" && draft) return closeZone();
  if (!shot && event.key === " " && mode === "object" && !$("take").disabled) act(takePhoto);
  else if (shot && event.key === "Enter") save();
  else if (shot && event.key.toLowerCase() === "n") saveEmpty();
  else if (shot && event.key === "Escape") skip();
  else return;
  event.preventDefault(); // otherwise Space or Enter also presses the focused button
};

// ---- Commands ----

const ACTIONS = [
  ["none:", "Nothing, only show it on the camera"],
  ["volume:up", "Volume up"], ["volume:down", "Volume down"], ["volume:mute", "Mute"],
  ["media:play", "Play or pause"], ["media:next", "Next song"], ["media:previous", "Previous song"],
  ["photo:", "Save a photo in captures"],
  ["sound:", "Play a warning sound"],
  ["keys:", "Press a keyboard shortcut…"],
  ["open:", "Open a website or program…"],
];

// A menu of actions, plus a text box for the ones that need more detail.
// `changed` is called when the action is complete, or null while it is not.
function actionPicker(action, name, changed = () => {}) {
  const box = document.createElement("div");
  box.className = "action";
  const menu = document.createElement("select");
  menu.setAttribute("aria-label", `What ${name} does`);
  menu.append(...ACTIONS.map(([value, text]) => new Option(text, value)));
  const detail = document.createElement("input");
  detail.autocomplete = "off";
  const typed = () => ["keys:", "open:"].includes(menu.value);
  const arrange = () => {
    const keys = menu.value === "keys:";
    detail.hidden = !typed();
    detail.placeholder = keys ? "e.g. ctrl+shift+s" : "https://… or a program's name";
    detail.setAttribute("aria-label", keys ? "Shortcut" : "Website or program");
    if (keys) detail.removeAttribute("list");
    else detail.setAttribute("list", "programs");
  };
  box.read = () => {
    const [kind, value] = menu.value.split(":");
    return { kind, value: typed() ? detail.value.trim() : value };
  };
  menu.value = `${action.kind}:${["keys", "open"].includes(action.kind) ? "" : action.value}`;
  if (typed()) detail.value = action.value;
  arrange();
  menu.onchange = () => {
    detail.value = "";
    arrange();
    if (typed()) detail.focus();
    else changed(box.read());
  };
  detail.onchange = () => { if (detail.value.trim()) changed(box.read()); };
  box.append(menu, detail);
  return box;
}

const KINDS = {
  pose: {
    name: "Name this pose", example: "spider", when: "When I hold it", record: "Record my hand",
    help: "Hold one pose for a few seconds and tilt your hand a little. Only these points are saved, never pictures.",
  },
  movement: {
    name: "Name this movement", example: "swipe left", when: "When I do it", record: "Record 5 times",
    help: "Hold your hand still, make the movement, then hold still again. You do it 5 times. Only the points are saved, never pictures.",
  },
};
function showKind() {
  for (const button of document.querySelectorAll("[data-kind]")) {
    button.setAttribute("aria-pressed", button.dataset.kind === kind);
  }
  $("name-label").textContent = KINDS[kind].name;
  $("command-name").placeholder = KINDS[kind].example;
  $("when-label").textContent = KINDS[kind].when;
  $("record").textContent = KINDS[kind].record;
}
function setKind(value) {
  kind = value;
  localStorage.setItem("kind", kind);
  showKind();
}
for (const button of document.querySelectorAll("[data-kind]")) {
  button.onclick = () => { setKind(button.dataset.kind); if (status) showCommands(); };
}
showKind();

const actionText = ({ kind, value }) =>
  kind === "none" ? "Does nothing"
    : kind === "photo" ? "Save a photo"
      : kind === "keys" ? value
        : kind === "open" ? `Open ${value.replace(/^https?:\/\/(www\.)?/, "")}`
          : ACTIONS.find(([key]) => key === `${kind}:${value}`)[1];

function openEditor(name) {
  const command = status.commands.find((c) => c.name === name);
  editing = command ? name : "";
  $("editor").hidden = !command;
  for (const button of $("poses").children) button.setAttribute("aria-pressed", button.dataset.name === editing);
  if (!command) return;
  $("editor-name").textContent = name;
  $("editor-tools").hidden = command.built_in;
  $("editor-action").replaceChildren(actionPicker(command.action, name, (action) =>
    act(async () => {
      try {
        await api("POST", "/api/commands", { name, action });
      } catch (error) {
        commandsKey = ""; // show what is really saved
        throw error;
      }
    })));
}

function showCommands() {
  const recording = status.recording;
  const active = Boolean(recording) && ["countdown", "recording"].includes(recording.state);
  $("record").hidden = active;
  $("record-cancel").hidden = !active;
  $("record").disabled = Boolean(status.camera.error) || status.camera.paused;
  $("record-text").textContent = recording && !active
    ? recording.message
    : KINDS[kind].help;
  for (const button of document.querySelectorAll("[data-kind]")) button.disabled = active;
  const key = JSON.stringify(status.commands);
  if (key === commandsKey) return; // so menus are not rebuilt while being used
  commandsKey = key;
  $("poses").replaceChildren(...status.commands.map((command) => {
    const { name, action } = command;
    const picture = command.path ? movementPortrait(command) : portrait(command.points);
    const button = tile(name, actionText(action), picture, false, () => {
      openEditor(editing === name ? "" : name);
      if (editing) $("editor").scrollIntoView({ block: "nearest", behavior: "smooth" });
    });
    button.dataset.name = name;
    return button;
  }));
  showGesture();
  openEditor(editing);
}

function showGesture() {
  for (const button of $("poses").children) button.classList.toggle("shown", button.dataset.name === shown);
}

$("editor-close").onclick = () => openEditor("");
$("again").onclick = () => {
  const { name, action, path } = status.commands.find((c) => c.name === editing);
  setKind(path ? "movement" : "pose");
  act(() => api("POST", "/api/recording", { name, action, movement: Boolean(path) }));
};
$("delete-command").onclick = () => {
  const name = editing;
  if (confirm(`Delete the command "${name}"?`)) act(() => api("DELETE", "/api/commands", { name }));
};

// ---- What the camera sees right now ----

let ghosts = 0;
function showMirror(hand, place, recording) {
  const mirror = $("mirror");
  const old = mirror.querySelector(".now");
  if (!recording && ghosts) { mirror.replaceChildren(); ghosts = 0; } else old?.remove();
  if (hand) {
    if (recording && !recording.movement && !recording.seconds && ghosts < 60) { // keep a trace of what is recorded
      mirror.append(drawHand(hand, "ghost"));
      ghosts += 1;
    }
    const now = drawHand(hand, "now");
    if (kind === "movement") { // where it is matters too
      now.setAttribute("transform", `translate(${(place[0] - 0.5) * 3} ${(place[1] - 0.5) * 3}) scale(.55)`);
    }
    mirror.append(now);
  }
  $("mirror-text").textContent = recording ? recording.message : hand ? shown || "" : "Raise your hand to the camera";
  $("record-bar").hidden = !recording;
  if (recording) $("record-bar").value = recording.percent;
}

// The light behind the page follows the hand; without a hand it goes home.
const still = matchMedia("(prefers-reduced-motion: reduce)");
let lampMoved = 0;
function moveLamp(place) {
  const now = performance.now();
  if (still.matches || now - lampMoved < 300) return;
  lampMoved = now;
  $("lamps").firstElementChild.style.transform = place
    ? `translate(${(place[0] - 0.5) * 90}vw, ${(place[1] - 0.5) * 90}vh)` : "";
}

// "A person showing victory and 2 cups"
const DOING = { "hand raised": "with a hand raised", "hands up": "with both hands up" };
const SIGNS = { "open hand": "an open hand", fist: "a fist", "thumbs up": "a thumbs up", "thumbs down": "a thumbs down" };
const showing = (sign) => (sign === "pointing" ? "pointing" : `showing ${SIGNS[sign] || sign}`);
function describe(seen) {
  const people = seen.filter((s) => s.label === "person");
  const signs = seen.filter((s) => s.label === "hand" && s.doing);
  let things = seen;
  if (people.length) things = things.filter((s) => s.label !== "face" && s.label !== "hand");
  if (people.length === 1 && signs.length) { // the hand is theirs, and says more than the pose
    things = things.map((s) => (s === people[0] ? { label: "person", doing: showing(signs[0].doing) } : s));
  }
  const groups = new Map();
  for (const { label, doing } of things) {
    const words = !doing ? label : label === "hand" ? `hand ${showing(doing)}` : `${label} ${DOING[doing] || doing}`;
    groups.set(words, (groups.get(words) || 0) + 1);
  }
  const parts = [...groups].sort(([a], [b]) => b.includes(" ") - a.includes(" ")).slice(0, 2).map(([words, n]) =>
    n > 1 ? `${n} × ${words}` : `${/^[aeiou]/.test(words) ? "an" : "a"} ${words}`);
  if (!parts.length) return "Nothing in view";
  const text = parts.join(" and ");
  return text[0].toUpperCase() + text.slice(1);
}

let nextSentence = "";
let sentenceSince = 0;
function showSentence(text) {
  // Wait until it settles, so it does not flicker with one odd frame.
  if (text !== nextSentence) { nextSentence = text; sentenceSince = performance.now(); }
  if (performance.now() - sentenceSince > 350 && $("sentence").textContent !== text) $("sentence").textContent = text;
}

$("mirror").setAttribute("viewBox", "-2.2 -2.3 4.4 4.4");
new EventSource("/live").onmessage = (event) => {
  const { seen, hand, place, gesture, movement, message, recording } = JSON.parse(event.data);
  const showingNow = movement || gesture || null;
  const off = !status || status.camera.error || status.camera.paused;
  showSentence(shot ? "Draw a box around it" : off ? "Camera off" : describe(seen));
  if (showingNow !== shown) { shown = showingNow; showGesture(); }
  showMirror(hand, place, recording);
  moveLamp(place);
  $("message").hidden = !message || Boolean(shot);
  $("message").textContent = message || "";
  $("count").hidden = !recording?.seconds || Boolean(shot);
  $("count").textContent = recording?.seconds || "";
};

const newAction = actionPicker({ kind: "media", value: "play" }, "the new command");
$("new-action").append(newAction);
$("new-command").onsubmit = (event) => {
  event.preventDefault();
  const name = $("command-name").value.trim().toLowerCase().replace(/\s+/g, " ");
  if (!name) return toast(`Give the ${kind} a name first`);
  if (status?.commands.some((c) => c.name === name && !c.built_in) && !confirm(`Record "${name}" again?`)) return;
  act(async () => {
    await api("POST", "/api/recording", { name, action: newAction.read(), movement: kind === "movement" });
    $("command-name").value = "";
  });
};
$("record-cancel").onclick = () => act(() => api("DELETE", "/api/recording"));
api("GET", "/api/programs")
  .then((names) => $("programs").replaceChildren(...names.map((n) => new Option(n))))
  .catch(() => {}); // only suggestions

// ---- Other controls ----

for (const button of document.querySelectorAll("[data-mode]")) {
  button.onclick = () => {
    mode = button.dataset.mode;
    localStorage.setItem("mode", mode);
    if (shot) setLabelling(false);
    closeZone();
    refresh();
  };
}
$("add-object").onclick = () => {
  document.querySelector('[data-mode="object"]').click();
  showMode();
  $("new-name").focus();
};
$("gallery").ontoggle = () => refresh();
$("remove-object").onclick = () => {
  const name = current;
  if (!confirm(`Remove "${name}" from the app? Its photos and training are moved to a "_removed" folder, not deleted.`)) return;
  act(async () => {
    if (status.objects.some((o) => o.name === name)) await api("DELETE", `/api/objects/${name}`);
    added = added.filter((n) => n !== name);
    galleryKey = "";
  });
};

function choose(name) {
  current = name;
  if (shot) setLabelling(false);
}
$("new-object").onsubmit = (event) => {
  event.preventDefault();
  const name = $("new-name").value.trim().toLowerCase().replace(/\s+/g, "-");
  if (!/^[a-z0-9][a-z0-9_-]*$/.test(name)) return toast("Use only letters, numbers, - and _ in the name");
  if (status?.detectors.some((d) => d.built_in && d.name === name)) return toast("That name is already used by a built-in detector");
  added.push(name);
  choose(name);
  $("new-name").value = "";
  $("new-name").blur();
  refresh();
};
$("camera-form").onsubmit = (event) => {
  event.preventDefault();
  $("source").blur();
  act(() => api("POST", "/api/camera", { source: $("source").value }));
};
$("gesture-control").onclick = () => act(() => api("POST", "/api/gestures", { on: !status.gesture_control }));
$("train").onclick = () => act(() => api("POST", "/api/train", { object: current }));
$("train-cancel").onclick = () => {
  if (confirm("Stop training? Progress from this training is lost.")) act(() => api("DELETE", "/api/train"));
};

async function poll() {
  if (!busy) await refresh();
  setTimeout(poll, 1000);
}
// zones.js, loaded next, starts it.
