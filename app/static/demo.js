const get = (id) => document.getElementById(id);
const browserMode = document.body.dataset.mode === "browser";
const form = get("translate-form");
const input = get("input");
const output = get("output");
const status = get("status");
const go = get("go");
let worker;

function updateCount() {
  get("count").textContent = `${input.value.length} / ${input.maxLength}`;
}

function runInBrowser(text, beamSize) {
  worker ??= new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.status) status.textContent = data.status;
      if (data.result) resolve(data.result);
      if (data.error) reject(new Error(data.error));
    };
    worker.onerror = () => {
      worker.terminate();
      worker = undefined;
      reject(new Error("The translation engine could not start. Reload the page and try again."));
    };
    worker.postMessage({ text, beamSize });
  });
}

async function runOnServer(text, beamSize) {
  const response = await fetch("./api/translate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, beam_size: beamSize }),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : response.statusText);
  return data;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (go.disabled) return;
  const text = input.value.trim();
  const beamSize = Number(get("beam").value);
  if (!text) {
    status.textContent = "Enter an English sentence to translate.";
    input.focus();
    return;
  }
  if (text.split(/\r\n?|\n/u).filter((line) => line.trim()).length > 32) {
    status.textContent = "Use up to 32 lines at a time.";
    return;
  }

  go.disabled = true;
  get("meta").textContent = "";
  status.textContent = "Translating…";
  output.className = "placeholder";
  output.removeAttribute("lang");
  output.textContent = "Working on your translation…";
  try {
    const result = await (browserMode ? runInBrowser(text, beamSize) : runOnServer(text, beamSize));
    output.className = result.translation ? "" : "placeholder";
    output.textContent = result.translation || "Try a shorter descriptive sentence.";
    if (result.translation) output.lang = "de";
    get("meta").textContent = `${result.latency_ms} ms · ${result.output_tokens} tokens`;
    status.textContent = "";
  } catch (error) {
    output.className = "error";
    output.textContent = error.message;
    status.textContent = "Translation failed.";
  } finally {
    go.disabled = false;
  }
});

input.addEventListener("input", updateCount);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    form.requestSubmit();
  }
});
updateCount();

const examples = [
  ["Cyclist", "A man is riding a bicycle down the street."],
  ["Snow day", "Two children are playing in the snow."],
  ["Dog walk", "A woman is walking her dog in the park."],
  ["Coffee break", "A woman is holding a cup of coffee."],
];
for (const [label, sentence] of examples) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "example";
  button.textContent = label;
  button.addEventListener("click", () => {
    if (go.disabled) return;
    input.value = sentence;
    updateCount();
    form.requestSubmit();
  });
  get("examples").append(button);
}

async function loadMetrics() {
  const response = await fetch(browserMode ? "./static/model/metrics.json" : "./api/info");
  if (!response.ok) return;
  const payload = await response.json();
  const metrics = browserMode ? payload : payload.benchmark;
  if (!metrics) return;

  const cpu = Object.keys(metrics.latency_single_sentence).find((key) => key.startsWith("cpu_"));
  get("parameters").textContent = `${metrics.model.parameters_m}M`;
  get("bleu").textContent = metrics.quality[`bleu_beam${metrics.beam_size}`];
  get("p95").textContent = `${metrics.latency_single_sentence[cpu].p95_ms} ms`;
  get("throughput").textContent = `${Math.round(metrics.throughput[cpu].tokens_per_sec).toLocaleString()} tok/s`;
  get("stats").hidden = false;
}

loadMetrics().catch((error) => console.warn("Benchmark metrics unavailable.", error));
