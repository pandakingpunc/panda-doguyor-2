// PyTorch (export.py) <-> Saf JS (web/engine.js) Tokenizer + Q4/Q8 Eşlik ve Hız Testi
import fs from 'node:fs';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const Panda2 = require('../web/engine.js');

const meta = JSON.parse(fs.readFileSync('web/weights/panda2.meta.json', 'utf8'));
const tokData = JSON.parse(fs.readFileSync('web/weights/tokenizer.web.json', 'utf8'));
const bin = fs.readFileSync('web/weights/panda2.q4.bin');
const ref = JSON.parse(fs.readFileSync('dev/parity_ref.json', 'utf8'));

const tok = new Panda2.BPETokenizer(tokData);
let tokOk = true;
for (const tc of ref.tok_cases) {
  const got = tok.encode(tc.text);
  const same = got.length === tc.ids.length && got.every((v, i) => v === tc.ids[i]);
  const rt = tok.decode(got, false);
  if (!same || rt !== tc.text) {
    console.error('TOKENIZER FARKI:', { text: tc.text, exp: tc.ids, got, rt });
    tokOk = false;
  }
}
if (!tokOk) process.exit(1);
console.log(`1) Tokenizer eşliği: ${ref.tok_cases.length}/${ref.tok_cases.length} BİREBİR (%100 OK)`);

const eng = new Panda2.Engine(meta, new Uint8Array(bin.buffer, bin.byteOffset, bin.byteLength));
eng.reset();
const logits = eng.prefill(ref.prompt_ids);
let maxDiff = 0, sumDiff = 0;
for (let i = 0; i < logits.length; i++) {
  const d = Math.abs(logits[i] - ref.q4_last_logits[i]);
  if (d > maxDiff) maxDiff = d;
  sumDiff += d;
}
const meanDiff = sumDiff / logits.length;
console.log(`2) Q4/Q8 ileri geçiş logit farkı: max=${maxDiff.toExponential(3)}, ort=${meanDiff.toExponential(3)}`);
if (maxDiff > 5e-3) {
  console.error('HATA: Logit farkı eşiği aştı!');
  process.exit(1);
}

// 3) Greedy 16 token eşliği + hız ölçümü
eng.reset();
const t0 = performance.now();
let curLogits = eng.prefill(ref.prompt_ids);
const tPrefill = performance.now() - t0;
const tGen0 = performance.now();
const gen = [];
for (let s = 0; s < ref.q4_greedy_ids.length; s++) {
  const nid = Panda2.sampleLogits(curLogits, { temperature: 0, repetitionPenalty: 1.0 });
  gen.push(nid);
  if (s + 1 < ref.q4_greedy_ids.length) {
    curLogits = eng.step(nid, true, true);
  }
}
const tGen = performance.now() - tGen0;
const greedySame = gen.length === ref.q4_greedy_ids.length && gen.every((v, i) => v === ref.q4_greedy_ids[i]);
console.log(`3) Greedy 16-token eşliği: ${greedySame ? 'BİREBİR (%100 OK)' : 'FARKLI!'}`);
if (!greedySame) {
  console.error('Beklenen:', ref.q4_greedy_ids);
  console.error('Alınan  :', gen);
  process.exit(1);
}
const tps = (gen.length / (tGen / 1000)).toFixed(1);
console.log(`4) Saf JS CPU Hızı (Node): prefill(${ref.prompt_ids.length} tok)=${tPrefill.toFixed(1)} ms | üretim=${(tGen / gen.length).toFixed(1)} ms/tok (${tps} tok/sn)`);
console.log(`5) Örnek çıktı: ${JSON.stringify(tok.decode(gen))}`);
