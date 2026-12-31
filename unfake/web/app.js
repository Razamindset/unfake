const input = document.querySelector("input");
const preview = document.querySelector("img");
const artwork = document.querySelector("svg");
const result = document.querySelector("#result");
const choose = document.querySelector("#choose");
const check = document.querySelector("#check");

choose.onclick = () => input.click();

input.onchange = () => {
  const file = input.files[0];
  if (preview.src) URL.revokeObjectURL(preview.src);
  const valid = file && file.size <= 10 * 1024 ** 2;
  preview.hidden = check.hidden = !valid;
  artwork.style.display = valid ? "none" : "";
  choose.textContent = valid ? "Change image" : "Choose an image";
  result.textContent = file && !valid ? "Choose a file up to 10 MiB." : "";
  if (valid) preview.src = URL.createObjectURL(file);
};

check.onclick = async () => {
  choose.disabled = check.disabled = true;
  result.textContent = "Checking the center crop…";
  try {
    const response = await fetch("/predict", { method: "POST", body: input.files[0] });
    const data = await response.json();
    result.textContent = response.ok
      ? `AI score ${data.ai_score.toFixed(3)} / 1. Higher scores suggest more signs of AI generation. This is an estimate, not proof.`
      : data.detail;
  } catch {
    result.textContent = "Couldn’t reach the image checker. Try again later.";
  } finally {
    choose.disabled = check.disabled = false;
  }
};
