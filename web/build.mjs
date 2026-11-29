import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const web = fileURLToPath(new URL("./", import.meta.url));
const root = join(web, "..");
const dist = join(root, "dist");
const staticDir = join(dist, "static");
const vendor = join(staticDir, "vendor");
const model = join(staticDir, "model");
const source = join(root, "app", "static");
mkdirSync(vendor, { recursive: true });
mkdirSync(model, { recursive: true });

const index = readFileSync(join(source, "index.html"), "utf8");
if (!index.includes('data-mode="server"')) throw new Error("Expected server mode in the shared demo page.");
writeFileSync(join(dist, "index.html"), index.replace('data-mode="server"', 'data-mode="browser"'));

for (const file of ["demo.css", "demo.js"]) copyFileSync(join(source, file), join(staticDir, file));
for (const file of ["translator.js", "worker.js"]) copyFileSync(join(web, file), join(staticDir, file));
for (const file of ["model.json", "encoder.onnx", "decoder_step.onnx"]) {
  copyFileSync(join(root, ".cache", "web-model", file), join(model, file));
}
copyFileSync(join(root, "artifacts", "tokenizer.json"), join(model, "tokenizer.json"));
copyFileSync(join(root, "results", "metrics.json"), join(model, "metrics.json"));

const ort = join(web, "node_modules", "onnxruntime-web");
const tokenizers = join(web, "node_modules", "@huggingface", "tokenizers");
for (const file of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
  copyFileSync(join(ort, "dist", file), join(vendor, file));
}
const ortVersion = JSON.parse(readFileSync(join(ort, "package.json"), "utf8")).version;
for (const [file, label] of [["LICENSE", "LICENSE"], ["ThirdPartyNotices.txt", "ThirdPartyNotices"]]) {
  const response = await fetch(`https://cdn.jsdelivr.net/gh/microsoft/onnxruntime@v${ortVersion}/${file}`);
  if (!response.ok) throw new Error(`Could not download ONNX Runtime ${file} (${response.status}).`);
  writeFileSync(join(vendor, `onnxruntime-${label}.txt`), Buffer.from(await response.arrayBuffer()));
}
copyFileSync(join(tokenizers, "dist", "tokenizers.mjs"), join(vendor, "tokenizers.mjs"));
copyFileSync(join(tokenizers, "LICENSE"), join(vendor, "tokenizers-LICENSE.txt"));
console.log("Built the static demo in dist/.");
