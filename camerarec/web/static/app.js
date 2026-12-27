"use strict";
const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const pen = canvas.getContext("2d");

let status = null;
let current = localStorage.getItem("object") || ""; // object being taught
let added = [];       // objects named in this session that have no photos yet
let shot = null;      // {id, image} while labelling a frozen picture
let boxes = [];       // [x1, y1, x2, y2] from 0 to 1
let drag = null;
let busy = false;
let uploads = [];     // chosen files still waiting to be labelled
let uploadTotal = 0;
let galleryKey = "";
let mode = localStorage.getItem("mode") || "object"; // what is being taught: object or command
let commandsKey = "";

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
  $("gesture-control").checked = status.gesture_control;
  const handsOn = status.detectors.some((d) => d.name === "hands" && d.on);
  $("gesture-status").textContent = !status.gesture_control ? "" : handsOn ? status.gesture_message : "Tick hands to use them.";
  showMode();
  showDetectors();
  showObject();
  showTraining();
  showCommands();
  await showGallery();
}

function showMode() {
  for (const button of document.querySelectorAll("[data-mode]")) {
    button.setAttribute("aria-pressed", button.dataset.mode === mode);
  }
  $("object-panel").hidden = mode !== "object";
  $("command-panel").hidden = mode !== "command";
}

function showDetectors() {
  const names = status.detectors.map((d) => d.name).join();
  if ($("detectors").dataset.names !== names) {
    $("detectors").dataset.names = names;
    $("detectors").replaceChildren(...status.detectors.map(({ name }) => {
      const label = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.dataset.name = name;
      box.onchange = () => act(() => api("POST", "/api/detectors", { name, on: box.checked }));
      label.append(box, ` ${name}`);
      return label;
    }));
  }
  for (const { name, on } of status.detectors) {
    document.querySelector(`#detectors [data-name="${name}"]`).checked = on;
  }
}

function info() {
  return status.objects.find((o) => o.name === current) || { with: 0, without: 0, model: null };
}

function showObject() {
  const names = [...new Set([...status.objects.map((o) => o.name), ...added])].sort();
  if (!names.includes(current)) current = names[0] || "";
  const select = $("object");
  if (select.dataset.names !== names.join()) {
    select.dataset.names = names.join();
    select.replaceChildren(...names.map((n) => new Option(n, n)));
  }
  $("object-work").hidden = !names.length;
  select.value = current;
  const counts = info();
  $("with-count").textContent = `${counts.with} of 150`;
  $("without-count").textContent = `${counts.without} of 40`;
  $("with-bar").value = counts.with;
  $("without-bar").value = counts.without;
  $("upload").disabled = !current;
  $("take").disabled = !current || Boolean(status.camera.error) || status.camera.paused;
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
  $("train-cancel").hidden = !active;
  $("train-bar").hidden = $("train-percent").hidden = !active;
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
  if (active) {
    if (job.state === "training") {
      const left = job.seconds_left < 60 ? "less than a minute" : `about ${Math.ceil(job.seconds_left / 60)} min`;
      text = `Training ${job.object}: round ${job.epoch} of ${job.epochs}, ${left} left. Keep the laptop plugged in and open.`;
    } else {
      text = job.state === "testing" ? "Testing on photos it has not seen…" : "Preparing the photos…";
    }
  } else if (failed) {
    text = `Training failed: ${job.error}`;
  } else if (!current) {
    text = "Name the thing you want it to recognise.";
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
  canvas.style.width = `min(100%, ${75 * canvas.width / canvas.height}vh)`; // fit tall photos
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
  pen.strokeStyle = "#ffc850";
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
  if (event.target.matches("input:not([type=checkbox]), select")) return;
  if (event.target.matches("summary")) return;
  if (!shot && event.key === " " && mode === "object" && !$("take").disabled) act(takePhoto);
  else if (shot && event.key === "Enter") save();
  else if (shot && event.key.toLowerCase() === "n") saveEmpty();
  else if (shot && event.key === "Escape") skip();
  else return;
  event.preventDefault(); // otherwise Space or Enter also presses the focused button
};

// ---- Commands ----

const ACTIONS = [
  ["none:", "Nothing, only show its name"],
  ["volume:up", "Volume up"], ["volume:down", "Volume down"], ["volume:mute", "Mute"],
  ["media:play", "Play or pause"], ["media:next", "Next song"], ["media:previous", "Previous song"],
  ["photo:", "Save a photo in captures"],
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

function record(name, action) {
  act(() => api("POST", "/api/recording", { name, action }));
}

function commandRow({ name, built_in, action }) {
  const row = document.createElement("div");
  row.className = "command";
  const head = document.createElement("header");
  const title = document.createElement("strong");
  title.textContent = name;
  head.append(title);
  const picker = actionPicker(action, name, (chosen) => act(async () => {
    try {
      await api("POST", "/api/commands", { name, action: chosen });
    } catch (error) {
      commandsKey = ""; // show what is really saved
      throw error;
    }
  }));
  if (!built_in) {
    const buttons = document.createElement("div");
    const again = document.createElement("button");
    again.textContent = "Record again";
    again.onclick = () => record(name, action);
    const remove = document.createElement("button");
    remove.textContent = "Delete";
    remove.onclick = () => {
      if (confirm(`Delete the command "${name}"?`)) act(() => api("DELETE", "/api/commands", { name }));
    };
    buttons.append(again, remove);
    head.append(buttons);
  }
  row.append(head, picker);
  return row;
}

function showCommands() {
  const recording = status.recording;
  const active = Boolean(recording) && ["countdown", "recording"].includes(recording.state);
  $("recording").hidden = !active;
  $("record").disabled = active || Boolean(status.camera.error) || status.camera.paused;
  if (active) $("record-bar").value = recording.percent;
  $("record-text").textContent = recording
    ? recording.message
    : "Hold one pose for a few seconds and tilt your hand a little. Only the points of your hand are saved, not pictures.";
  const key = JSON.stringify(status.commands);
  if (key === commandsKey) return; // so menus are not rebuilt while being used
  commandsKey = key;
  const mine = status.commands.filter((c) => !c.built_in);
  if (mine.length) $("my-commands").replaceChildren(...mine.map(commandRow));
  else $("my-commands").textContent = "None yet.";
  $("built-in-commands").replaceChildren(...status.commands.filter((c) => c.built_in).map(commandRow));
}

const newAction = actionPicker({ kind: "media", value: "play" }, "the new pose");
$("new-action").append(newAction);
$("new-command").onsubmit = (event) => {
  event.preventDefault();
  const name = $("command-name").value.trim().toLowerCase().replace(/\s+/g, " ");
  if (!name) return toast("Give the pose a name first");
  if (status?.commands.some((c) => c.name === name && !c.built_in) && !confirm(`Record "${name}" again?`)) return;
  act(async () => {
    await api("POST", "/api/recording", { name, action: newAction.read() });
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
    refresh();
  };
}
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
  localStorage.setItem("object", name);
  if (shot) setLabelling(false);
}
$("object").onchange = (event) => { choose(event.target.value); event.target.blur(); refresh(); };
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
$("gesture-control").onchange = (event) => {
  const on = event.target.checked;
  act(() => api("POST", "/api/gestures", { on }));
};
$("train").onclick = () => act(() => api("POST", "/api/train", { object: current }));
$("train-cancel").onclick = () => {
  if (confirm("Stop training? Progress from this training is lost.")) act(() => api("DELETE", "/api/train"));
};

async function poll() {
  if (!busy) await refresh();
  setTimeout(poll, 1000);
}
poll();
