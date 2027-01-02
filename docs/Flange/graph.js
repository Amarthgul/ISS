// Public page settings. Add acknowledgements as "link label": "URL".
const SHOW_PURCHASE_LINKS = false;
const ACKNOWLEDGEMENTS = {
  "Wikipedia · Flange focal distance": "https://en.wikipedia.org/wiki/Flange_focal_distance",
  "Fotodiox adapters": "https://fotodioxpro.com/collections/lens-mount-adapters",
  "Laina adapters": "https://kongfulaina.com/collections/laina-adapter"
};

const $ = selector => document.querySelector(selector);
const viewport = $("#viewport");
const scene = $("#scene");
const panel = $("aside");
const credits = $("#acknowledgements");
const names = Object.keys(mounts);
const count = Object.values(adapters).reduce((sum, group) => sum + Object.keys(group).length, 0);
$("#counts").textContent = `${names.length} mounts · ${count} adapters`;
for (const name of [...names].sort()) $("#picker").add(new Option(name));
$("#credits").onclick = () => credits.showModal();
$("#references").innerHTML = Object.entries(ACKNOWLEDGEMENTS).map(([label, url]) =>
  `<li><a href="${url}" target="_blank" rel="noopener">${label} ↗</a></li>`
).join("");

let selectedMount = "", selectedPeer = "", inbound = false;
let connections = {}, related = [];
let width, height, scale, fitScale, left, topOffset;

function select(name = "", showInbound = false) {
  if (name === selectedMount && showInbound === inbound) {
    if (selectedPeer) selectAdapter();
    return;
  }
  if (document.startViewTransition && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    document.startViewTransition(() => showMount(name, showInbound));
  } else {
    showMount(name, showInbound);
  }
}

function showMount(name, showInbound) {
  selectedMount = name;
  selectedPeer = "";
  inbound = showInbound;
  connections = (inbound ? inboundAdapters : adapters)[name] ?? {};
  related = Object.keys(connections);
  panel.hidden = !name;
  $("#overview").hidden = !name;
  $("#lines").hidden = !related.length;
  $("#keys").hidden = !!related.length;
  $("#picker").value = name;
  scene.classList.toggle("focus", !!name);
  if (name) {
    showDetails();
    showList();
  }
  draw();
}

// Keep the mount layout, zoom and pan intact while inspecting an adapter.
function selectAdapter(name = "") {
  selectedPeer = name;
  markConnection();
  for (const row of $("#list").children) {
    row.setAttribute("aria-pressed", row.dataset.to === name);
  }
  showDetails();
}

function markConnection() {
  for (const item of scene.querySelectorAll("[data-to]")) {
    item.classList.toggle("selected", item.dataset.to === selectedPeer);
  }
}

function back() {
  if (selectedPeer) selectAdapter();
  else select();
}

function adapterPair(peer) {
  return inbound ? [peer, selectedMount] : [selectedMount, peer];
}

function showDetails() {
  const details = $("#details");
  if (selectedPeer) {
    const adapter = connections[selectedPeer];
    const [lens, body] = adapterPair(selectedPeer);
    const delta = Number((mounts[lens].flange - mounts[body].flange).toFixed(3));
    details.innerHTML = `
      <button class="back">← ${selectedMount} details</button>
      <h2>${lens} → ${body}</h2>
      <p class="status"><i class="${adapter.line}"></i>
        ${adapter.line === "solid" ? "Commercial · infinity focus" : "Custom or no infinity focus"}</p>
      <dl>
        <dt>Lens flange distance</dt><dd>${mounts[lens].flange} mm</dd>
        <dt>Body flange distance</dt><dd>${mounts[body].flange} mm</dd>
        <dt>Difference (lens − body)</dt><dd>${delta > 0 ? "+" : ""}${delta} mm</dd>
      </dl>
      ${adapter.note ? `<p>${adapter.note}</p>` : ""}
      ${SHOW_PURCHASE_LINKS && adapter.url ? `<a href="${adapter.url}" target="_blank" rel="noopener">${adapter.product} ↗</a>` : ""}`;
    $(".back").onclick = back;
  } else {
    const mount = mounts[selectedMount];
    details.innerHTML = `
      <div class="mount-heading">
        <h2>${selectedMount}</h2>
        <button id="direction" title="${inbound ? "Show camera mounts for these lenses" : "Show lens mounts for this camera"}">
          Show ${inbound ? "outbound" : "inbound"}
        </button>
      </div>
      <dl>
        <dt>Flange distance</dt><dd>${mount.flange} mm</dd>
        <dt>Inner diameter</dt><dd>${mount.diameter === null ? "—" : mount.diameter + " mm"}</dd>
        <dt>Camera type</dt><dd>${mount.type}</dd>
        <dt>Mount type</dt><dd>${mount.coupling}</dd>
      </dl>
      ${mount.note ? `<p>${mount.note}</p>` : ""}`;
    $("#direction").onclick = () => select(selectedMount, !inbound);
  }
  panel.scrollTop = 0;
}

function showList() {
  $("#listTitle").innerHTML = `${inbound ? "Accepts lenses from" : "Adaptable to"} <span>${related.length}</span>`;
  const list = $("#list");
  list.replaceChildren();
  if (!related.length) list.innerHTML = `<p>No ${inbound ? "inbound" : "outbound"} adapters recorded for this mount yet.</p>`;
  for (const name of related) {
    const row = document.createElement("button");
    row.className = "row";
    row.setAttribute("aria-pressed", "false");
    row.innerHTML = `<i class="${connections[name].line}"></i>${name}<small>${mounts[name].flange} mm</small>`;
    connect(row, name);
    list.append(row);
  }
}

// A list entry and its SVG path address the same directed edge.
function connect(element, name) {
  element.dataset.to = name;
  element.onclick = () => selectAdapter(name);
  element.onpointerenter = element.onpointerleave = event => {
    for (const item of document.querySelectorAll(`[data-to="${name}"]`)) {
      item.classList.toggle("highlight", event.type === "pointerenter");
    }
  };
}

function draw() {
  const visible = selectedMount ? [selectedMount, ...related] : names;
  const w = viewport.clientWidth, h = viewport.clientHeight;
  const compact = related.length > 3 && (w < 760 || related.length > 12);
  scene.classList.toggle("compact", compact);
  const minWidth = selectedMount ? Math.max(370, related.length * (compact ? 71 : 114) + 68) : 1460;
  const minHeight = selectedMount ? 360 : 720;
  fitScale = Math.min(1, w / minWidth, h / minHeight);
  // Start narrow screens near the middle of the overview. Fit shows the full chart.
  const initial = selectedMount ? fitScale : Math.max(fitScale, .75);
  width = Math.max(minWidth, w / initial);
  height = Math.max(minHeight, h / initial);
  scene.style.width = width + "px";
  scene.style.height = height + "px";

  const distances = visible.map(name => mounts[name].flange);
  let low = selectedMount ? Math.min(...distances) : 0;
  let high = selectedMount ? Math.max(...distances) : Math.max(115, ...distances);
  if (high === low) {
    low -= 5;
    high += 5;
  }
  const margin = selectedMount ? 68 : 31;
  const unit = (height - 2 * margin) / (high - low);
  const y = mm => margin + (high - mm) * unit;
  const step = !selectedMount ? 10 : unit < 17 ? 5 : unit < 36 ? 2 : 1;
  let grid = "";
  for (let mm = Math.ceil(low); mm <= high; mm++) {
    const pos = y(mm);
    if (mm % step === 0) {
      grid += `<path d="M47 ${pos}H${width}"/><text x="38" y="${pos + 4}">${mm}</text>`;
    } else {
      grid += `<path d="M47 ${pos}h7"/>`;
      if (mm % (step / 2) === 0) grid += `<path class="minor" d="M54 ${pos}H${width}"/>`;
    }
  }
  $("#grid").innerHTML = grid;
  const nodes = $("#nodes");
  nodes.replaceChildren();
  $("#edges").replaceChildren();
  const points = {};
  for (const name of visible) {
    const mount = mounts[name];
    const node = document.createElement("button");
    node.className = name === selectedMount ? "node source" : "node";
    // Match each mount across layouts even when its label and scale change.
    node.style.viewTransitionName = "mount-" + names.indexOf(name);
    node.dataset.brand = name.split(/[ -]/)[0];
    node.dataset.to = name;
    const directions = selectedMount ? "" : (adapters[name] ? "↗" : "") + (inboundAdapters[name] ? "↙" : "");
    node.innerHTML = `${name}${directions ? `<sup>${directions}</sup>` : ""}
      <small>${mount.flange} mm${selectedMount ? "" : " · " + (mount.coupling === "Screw" ? "S" : "B")}</small>`;
    node.onclick = () => select(name, name === selectedMount && inbound);
    nodes.append(node);
    points[name] = {node, y: y(mount.flange)};
  }
  if (selectedMount) focusLayout(points, compact);
  else overviewLayout(points);
  for (const point of Object.values(points)) {
    point.node.style.left = point.x + "px";
    point.node.style.top = point.y + "px";
  }
  center(initial);
  if (selectedPeer) markConnection();
}

// Start at the original SVG pins. Separate overlapping labels along the
// shorter axis, sharing the displacement between both labels.
function overviewLayout(points) {
  const labels = Object.values(points);
  for (const [name, point] of Object.entries(points)) {
    point.x = 136 + (mounts[name].x - 68) * (width - 226) / 855;
    const anchor = point.y;
    point.half = point.node.offsetWidth / 2;
    point.node.onpointerenter = () => {
      $("#edges").innerHTML = `<path class="guide" d="M47 ${anchor}H${width}"/>`;
    };
    point.node.onpointerleave = () => $("#edges").replaceChildren();
  }
  for (let pass = 0; pass < 24; pass++) {
    for (let i = 0; i < labels.length; i++) {
      const a = labels[i];
      for (let j = 0; j < i; j++) {
        const b = labels[j];
        const dx = (a.half + b.half + 7 - Math.abs(a.x - b.x)) / 2;
        const dy = (42 - Math.abs(a.y - b.y)) / 2;
        if (dx <= 0 || dy <= 0) continue;
        if (dx < dy) {
          const shift = a.x >= b.x ? dx : -dx;
          a.x += shift;
          b.x -= shift;
        } else {
          const shift = a.y >= b.y ? dy : -dy;
          a.y += shift;
          b.y -= shift;
        }
      }
    }
  }
}

// Share one set of horizontal slots across both sides of the flange distance.
// Nearly identical distances need separate slots even when one is above and one below.
function focusLayout(points, compact) {
  const origin = points[selectedMount];
  origin.x = (width + 44) / 2;
  const inset = compact ? 41 : 66;
  const distance = name => Math.abs(points[name].y - origin.y);
  const group = [...related].sort((a, b) => distance(a) - distance(b));
  const span = Math.max(1, group.length - 1);
  const near = group.filter(name => distance(name) < 85).length;
  group.forEach((name, i) => {
    const end = points[name];
    const slot = i % 2 ? group.length - 1 - (i - 1) / 2 : i / 2;
    const side = i < near;
    end.x = group.length === 1 ? origin.x : 44 + inset + slot * (width - 44 - 2 * inset) / span;
    const [lens, body] = adapterPair(name);
    const start = points[lens], finish = points[body];
    const spread = inbound ? (slot - (group.length - 1) / 2) * Math.min(29, (finish.node.offsetWidth - 18) / span) : 0;
    const x = side ? finish.x - Math.sign(finish.x - start.x) * (finish.node.offsetWidth / 2 + 9) : finish.x + spread;
    let y = finish.y;
    let curve;
    if (!side) {
      y -= Math.sign(y - start.y) * (finish.node.offsetHeight / 2 + 9);
      const mid = (start.y + y) / 2;
      curve = inbound ? `C${start.x} ${mid} ${x} ${mid}` : `Q${x} ${start.y}`;
    } else if (near > 2) {
      // Separate connections along the same grid line into lanes outside the labels.
      const direction = origin.y > height / 2 ? 1 : -1;
      const lane = 1 - Math.floor(i / 2) / Math.ceil(near / 2);
      const room = Math.min(origin.y, height - origin.y);
      const bend = origin.y + direction * Math.min(150, room * 1.1) * lane;
      if (inbound) y += direction * (lane - .5) * 36;
      curve = `C${start.x} ${bend} ${(start.x + x) / 2} ${bend}`;
    } else {
      curve = `Q${start.x} ${y}`;
    }
    const d = `M${start.x} ${start.y} ${curve} ${x} ${y}`;
    const edge = document.createElementNS("http://www.w3.org/2000/svg", "g");
    edge.style.setProperty("--origin", `${start.x}px ${start.y}px`);
    edge.setAttribute("class", "edge " + connections[name].line);
    edge.innerHTML = `<title>${lens} → ${body}</title><path class="hit" d="${d}"/><path class="line" d="${d}"/>`;
    connect(edge, name);
    $("#edges").append(edge);
  });
}

function position() {
  const limit = (pos, size) => size > 0 ? size / 2 : Math.max(size, Math.min(0, pos));
  left = limit(left, viewport.clientWidth - width * scale);
  topOffset = limit(topOffset, viewport.clientHeight - height * scale);
  scene.style.transform = `translate(${left}px, ${topOffset}px) scale(${scale})`;
  $("#out").disabled = scale <= fitScale;
  $("#in").disabled = scale >= 4;
}

function center(value) {
  scale = value;
  left = (viewport.clientWidth - width * scale) / 2;
  topOffset = (viewport.clientHeight - height * scale) / 2;
  position();
}

function zoom(factor, x = viewport.clientWidth / 2, y = viewport.clientHeight / 2) {
  const next = Math.max(fitScale, Math.min(4, scale * factor));
  left = x - (x - left) * next / scale;
  topOffset = y - (y - topOffset) * next / scale;
  scale = next;
  position();
}

let drag;
viewport.onpointerdown = event => {
  drag = {x: event.clientX, y: event.clientY, left, topOffset};
};
viewport.onpointermove = event => {
  if (!drag) return;
  const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
  if (Math.hypot(dx, dy) < 4) return;
  viewport.setPointerCapture(event.pointerId);
  left = drag.left + dx;
  topOffset = drag.topOffset + dy;
  position();
};
window.addEventListener("pointerup", () => { drag = null; });
viewport.onpointercancel = () => { drag = null; };
viewport.onclick = event => {
  if (selectedMount && !event.target.closest(".node, .edge") && event.target !== viewport) back();
};
viewport.onwheel = event => {
  event.preventDefault();
  const rect = viewport.getBoundingClientRect();
  zoom(Math.exp(-event.deltaY * .0015), event.clientX - rect.left, event.clientY - rect.top);
};
$("#in").onclick = () => zoom(1.25);
$("#out").onclick = () => zoom(.8);
$("#fit").onclick = () => center(fitScale);
$("#picker").onchange = event => select(event.target.value);
$("#overview").onclick = () => select();
document.onkeydown = event => {
  if (event.key === "Escape" && !credits.open) back();
};
window.onresize = draw;
draw();
