import { env, InferenceSession, Tensor } from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.mjs";

env.wasm.numThreads = 1;
env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;

async function modelJson(file) {
  const response = await fetch(new URL(`./model/${file}`, import.meta.url));
  if (!response.ok) throw new Error(`The demo could not load ${file}.`);
  return response.json();
}

function ints(values, shape) {
  return new Tensor("int64", BigInt64Array.from(values, BigInt), shape);
}

function nextBeams(beams, logits, vocabSize, beamSize, eos) {
  const candidates = [];
  function keep(score, token, parent) {
    if (candidates.length === beamSize && score <= candidates.at(-1).score) return;
    const index = candidates.findIndex((item) => item.score < score);
    candidates.splice(index < 0 ? candidates.length : index, 0, { score, token, parent });
    if (candidates.length > beamSize) candidates.pop();
  }

  for (const [parent, beam] of beams.entries()) {
    if (beam.finished) {
      keep(beam.score, eos, parent);
      continue;
    }
    const row = logits.subarray(parent * vocabSize, (parent + 1) * vocabSize);
    let maximum = -Infinity;
    for (const value of row) maximum = Math.max(maximum, value);
    let sum = 0;
    for (const value of row) sum += Math.exp(value - maximum);
    const offset = beam.score - maximum - Math.log(sum);
    for (let token = 0; token < row.length; token++) {
      keep(offset + row[token], token, parent);
    }
  }

  return candidates.map((candidate) => {
    const previous = beams[candidate.parent];
    return {
      ...candidate,
      history: previous.finished ? previous.history : [...previous.history, candidate.token],
      finished: previous.finished || candidate.token === eos,
    };
  });
}

export async function loadTranslator() {
  const options = { executionProviders: ["wasm"] };
  const [config, tokenizerData, encoder] = await Promise.all([
    modelJson("model.json"),
    modelJson("tokenizer.json"),
    InferenceSession.create(new URL("./model/encoder.onnx", import.meta.url).href, options),
  ]);
  const decoder = await InferenceSession.create(new URL("./model/decoder_step.onnx", import.meta.url).href, options);
  const tokenizer = new Tokenizer(tokenizerData, { clean_up_tokenization_spaces: false });

  async function decode(source, beamSize) {
    const { eos_id: eos, pad_id: pad, bos_id: bos, vocab_size: vocabSize } = config;
    const encoded = await encoder.run({ source: ints(source, [1, source.length]) });
    const cacheShape = [1, config.n_heads, 0, config.head_size];
    const cache = {};
    for (let i = 0; i < config.decoder_layers * 2; i++) {
      cache[`past_${i}`] = new Tensor("float32", new Float32Array(), cacheShape);
    }

    let beams = [{ score: 0, parent: 0, token: bos, history: [], finished: false }];
    const maxLength = Math.min(Math.floor(source.length * 1.5) + 10, config.max_len - 1);
    for (let step = 0; step < maxLength; step++) {
      const result = await decoder.run({
        ...encoded, ...cache,
        token: ints(beams.map((beam) => beam.token), [beams.length, 1]),
        parent: ints(beams.map((beam) => beam.parent), [beams.length]),
        position: ints([step], []),
      });
      beams = nextBeams(beams, result.logits.data, vocabSize, beamSize, eos);
      if (beams.every((beam) => beam.finished)) break;
      for (let i = 0; i < config.decoder_layers * 2; i++) {
        cache[`past_${i}`] = result[`present_${i}`];
      }
    }

    const normalized = (beam) => beam.score / (((5 + beam.history.length) / 6) ** 0.6);
    const best = beams.reduce((best, beam) => normalized(beam) > normalized(best) ? beam : best);
    return best.history.filter((id) => id !== eos && id !== pad);
  }

  return async (text, beamSize) => {
    const start = performance.now();
    const lines = text.split(/\r\n?|\n/u).map((line) => line.trim()).filter(Boolean);
    const translations = [];
    let outputTokens = 0;
    for (const line of lines) {
      const ids = tokenizer.encode(line).ids.slice(0, config.max_src_len);
      const target = await decode(ids.length ? ids : [config.pad_id], beamSize);
      translations.push(target.length ? tokenizer.decode(target, { skip_special_tokens: true }) : "");
      outputTokens += target.length;
    }
    return {
      translation: translations.join("\n"), output_tokens: outputTokens,
      latency_ms: Math.round((performance.now() - start) * 10) / 10,
    };
  };
}
