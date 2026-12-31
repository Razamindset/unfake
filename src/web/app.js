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

function select(candidate, source = "") {
  if (!candidate || check.disabled) return;
  if (preview.src) URL.revokeObjectURL(preview.src);
  const valid = ["image/jpeg", "image/png", "image/webp"].includes(candidate.type)
    && candidate.size <= 10 * 1024 ** 2;
  file = valid ? candidate : null;
  get("#origin").hidden = !valid || !source;
  get("#origin").textContent = source;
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

function showSummary({ verdict, ai_score, ai_votes, real_votes, center_verdict, center_score }) {
  const total = ai_votes + real_votes;
  const percent = votes => Number((100 * votes / total).toFixed(1)) + "%";
  const summary = get("#summary").content.cloneNode(true);
  summary.querySelector("h2").textContent = {
    real: "Image looks real",
    ai: "Image looks AI-generated",
    inconclusive: "Inconclusive · tied vote"
  }[verdict];
  summary.querySelector(".average").textContent =
    `Average AI score ${ai_score.toFixed(3)} / 1 · ${total} ${total === 1 ? "crop" : "crops"}`;
  summary.querySelector(".real").textContent = `Real votes ${percent(real_votes)}`;
  summary.querySelector(".ai").textContent = `AI votes ${percent(ai_votes)}`;
  summary.querySelector(".split").style.setProperty("--real", percent(real_votes));
  const center = summary.querySelector(".comparison b");
  center.textContent = center_verdict === "ai" ? "AI-generated" : "Real";
  center.className = center_verdict;
  const centerDisplay = center_score < 0.5 && center_score.toFixed(3) === "0.500"
    ? "< 0.500" : center_score.toFixed(3);
  summary.querySelector(".center-score").textContent = `AI score ${centerDisplay} / 1`;
  summary.querySelector(".difference").hidden = verdict === "inconclusive" || verdict === center_verdict;
  result.replaceChildren(summary);
}

check.onclick = async () => {
  choose.disabled = check.disabled = true;
  get("#gallery").inert = true;
  result.textContent = "Scoring crops across the image…";
  try {
    const response = await fetch("/predict?heatmap=true", { method: "POST", body: file });
    const data = await response.json();
    if (!response.ok) {
      result.textContent = data.detail;
      return;
    }
    showSummary(data);
    drawMap(data.heatmap);
    check.hidden = true;
    choose.textContent = "Check another image";
  } catch {
    result.textContent = "Analysis unavailable. Check the server and try again.";
  } finally {
    choose.disabled = check.disabled = false;
    get("#gallery").inert = false;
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
    result.append("This image fits in one crop, so there is no regional comparison.");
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
  get("#caption").textContent = (resized ? "Scanned a reduced copy. " : "") +
    "Colors show average scores where crops overlap.";
  get("#controls").hidden = false;
  show.checked = true;
  opacity.value = 55;
  toggleMap();
}

async function loadExamples() {
  const response = await fetch("/examples");
  if (!response.ok) return;
  const names = await response.json();
  for (const name of names) {
    const known = !name.startsWith("local/");
    const label = known && name.startsWith("ai-") ? "AI-generated"
      : known && name.startsWith("photo-") ? "Photo" : "Unverified";
    const title = name.split("/").pop().replace(/\.[^.]+$/, "").replace(/^(ai|photo)-/, "").replaceAll("-", " ");
    const button = document.createElement("button");
    const thumb = new Image();
    thumb.alt = title;
    thumb.src = "/examples/" + name.split("/").map(encodeURIComponent).join("/");
    button.append(thumb, label);
    button.onclick = async () => {
      try {
        const image = await fetch(thumb.src);
        if (!image.ok) throw Error();
        select(await image.blob(), `Source · ${label} · ${title}`);
      } catch {
        result.textContent = "Example unavailable. Refresh the page or choose another image.";
      }
      drop.scrollIntoView({ block: "start" });
    };
    get("#gallery").append(button);
  }
  get("#examples").hidden = !names.length;
}
loadExamples().catch(() => { get("#examples").hidden = true; });
