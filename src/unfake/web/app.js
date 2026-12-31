const get = selector => document.querySelector(selector);
const input = get("input"), preview = get("img"), drop = get("#drop");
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
  preview.hidden = check.hidden = !valid;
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
  result.textContent = "Analyzing center crop…";
  try {
    const response = await fetch("/predict", { method: "POST", body: file });
    const data = await response.json();
    if (!response.ok) {
      result.textContent = data.detail;
      return;
    }
    const title = document.createElement("h2");
    title.textContent = data.ai_score >= 0.5 ? "Likely AI-generated" : "Likely real";
    result.replaceChildren(title, `AI score ${data.ai_score.toFixed(3)} / 1. This estimate can be wrong. Check the original source.`);
  } catch {
    result.textContent = "Analysis unavailable. Check the server and try again.";
  } finally {
    choose.disabled = check.disabled = false;
  }
};
