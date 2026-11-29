import { loadTranslator } from "./translator.js";

let translate;

self.onmessage = async ({ data: { text, beamSize } }) => {
  try {
    if (!translate) {
      self.postMessage({ status: "Downloading the model…" });
      translate = await loadTranslator();
    }
    self.postMessage({ status: "Translating…" });
    self.postMessage({ result: await translate(text, beamSize) });
  } catch (error) {
    console.error(error);
    self.postMessage({ error: "The model could not run. Retry in a current browser." });
  }
};
