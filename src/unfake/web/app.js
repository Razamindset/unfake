const get = selector => document.querySelector(selector);
const input = get("input[type=file]"), preview = get("img"), drop = get("#drop");
const choose = get("#choose"), check = get("#check"), result = get("#result");
let file;

async function readiness() {
  const status = get("#status");
  try {
    const response = await fetch("/health");
    const data = await response.json();
    status.textContent = response.ok ? "Model ready" : data.detail;
    status.classList.toggle("ready", response.ok);
    if (response.ok) return;
  } catch {
    status.textContent = "Server offline";
    status.classList.remove("ready");
  }
  setTimeout(readiness, 5000);
}
readiness();

function select(candidate) {
  if (!candidate || check.disabled) return;
  if (preview.src) URL.revokeObjectURL(preview.src);
  const valid = ["image/jpeg", "image/png", "image/webp"].includes(candidate.type)
    && candidate.size <= 10 * 1024 ** 2;
  file = valid ? candidate : null;
  result.textContent = valid ? "" : "Choose a JPG, PNG or WebP file up to 10 MiB.";
  get("#controls").hidden = canvas.hidden = outline.hidden = true;
  get("#viewer").hidden = check.hidden = !valid;
  check.textContent = "Analyze image";
  drop.classList.toggle("loaded", valid);
  get("#empty").hidden = valid;
  choose.textContent = valid ? "Change image" : "Choose image";
  choose.classList.toggle("secondary", valid);
  if (valid) preview.src = URL.createObjectURL(file);
}
choose.onclick = () => input.click();
input.onchange = () => { select(input.files[0]); input.value = ""; };
drop.ondragover = event => { event.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove("over");
  select(event.dataTransfer.files[0]);
};

check.onclick = async () => {
  choose.disabled = check.disabled = true;
  result.textContent = "Scanning the center and overlapping regions…";
  try {
    const response = await fetch("/predict?heatmap=true", { method: "POST", body: file });
    const data = await response.json();
    if (!response.ok) {
      result.textContent = data.detail;
      return;
    }
    const title = document.createElement("h2");
    title.textContent = data.ai_score >= 0.5 ? "Center crop looks AI-generated" : "Center crop looks real";
    result.replaceChildren(title, `Center AI score ${data.ai_score.toFixed(3)} / 1`);
    drawMap(data.heatmap);
    check.hidden = true;
    choose.textContent = "Check another image";
  } catch {
    result.textContent = "Analysis unavailable. Check the server and try again.";
  } finally {
    choose.disabled = check.disabled = false;
  }
};

const canvas = get("canvas"), outline = get("#outline");
const opacity = get("#opacity"), show = get("#show"), peak = get("#peak");

function toggleMap() {
  canvas.hidden = !show.checked;
  opacity.disabled = !show.checked;
  canvas.style.opacity = opacity.value / 100;
  get(".legend").hidden = !show.checked;
}
show.onchange = toggleMap;
opacity.oninput = toggleMap;

function drawMap({ width, height, size, xs, ys, scores, resized }) {
  const count = xs.length * ys.length;
  if (count === 1) {
    result.append(" · This image fits in one crop, so no regional comparison is possible.");
    return;
  }
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const windows = scores.flatMap((row, j) =>
    row.map((score, i) => ({ score, x: xs[i], y: ys[j] })));

  // Scores are constant between window edges. Paint each region just once.
  function edges(starts, limit) {
    const ends = starts.map(n => Math.min(n + size, limit));
    return [...new Set([...starts, ...ends])].sort((a, b) => a - b);
  }
  const X = edges(xs, width), Y = edges(ys, height);
  for (let j = 0; j < Y.length - 1; j++) {
    for (let i = 0; i < X.length - 1; i++) {
      const x = X[i], y = Y[j];
      const hits = windows.filter(w => w.x <= x && x < w.x + size && w.y <= y && y < w.y + size);
      const score = hits.reduce((sum, w) => sum + w.score, 0) / hits.length;
      ctx.fillStyle = `hsl(${220 * (1 - score)} 92% 52%)`;
      ctx.fillRect(x, y, X[i + 1] - x, Y[j + 1] - y);
    }
  }

  const top = windows.reduce((a, b) => a.score > b.score ? a : b);
  Object.assign(outline.style, {
    left: top.x / width * 100 + "%", top: top.y / height * 100 + "%",
    width: Math.min(1, size / width) * 100 + "%", height: Math.min(1, size / height) * 100 + "%"
  });
  outline.hidden = true;
  peak.setAttribute("aria-pressed", "false");
  peak.textContent = `Show highest crop · ${top.score.toFixed(3)}`;
  peak.onclick = () => {
    outline.hidden = !outline.hidden;
    peak.setAttribute("aria-pressed", String(!outline.hidden));
    peak.textContent = `${outline.hidden ? "Show" : "Hide"} highest crop · ${top.score.toFixed(3)}`;
  };
  get("#caption").textContent = `${count} crops${resized ? " on a reduced copy" : ""}. Colors show average scores, not exact edit boundaries.`;
  get("#controls").hidden = false;
  show.checked = true;
  opacity.value = 55;
  toggleMap();
}
