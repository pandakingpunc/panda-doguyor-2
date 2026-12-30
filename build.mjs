// Panda Doğuyor 2 — Tek dosya index.html derleyici (sıfır npm bağımlılığı, file:// uyumlu)
import fs from 'node:fs';
import path from 'node:path';

const root = process.cwd();
const outPath = process.argv.includes('--out')
  ? process.argv[process.argv.indexOf('--out') + 1]
  : path.join(root, 'index.html');

const tpl = fs.readFileSync(path.join(root, 'web/template.html'), 'utf8');
const css = fs.readFileSync(path.join(root, 'web/style.css'), 'utf8');
const metaStr = fs.readFileSync(path.join(root, 'web/weights/panda2.meta.json'), 'utf8');
const tokStr = fs.readFileSync(path.join(root, 'web/weights/tokenizer.web.json'), 'utf8');
const binBuf = fs.readFileSync(path.join(root, 'web/weights/panda2.q4.bin'));
const b64 = binBuf.toString('base64');

const scripts = ['web/engine.js', 'web/brain3d.js', 'web/app.js']
  .map((f) => fs.readFileSync(path.join(root, f), 'utf8'));

// </script> sızmasına karşı güvenli JSON gömme
const safeJson = (s) => s.replace(/<\/script/gi, '<\\/script');

const dataBlock = `<script>
(function(r){
  const P = (r.Panda2 = r.Panda2 || {});
  P.META = ${safeJson(metaStr)};
  P.TOKENIZER = ${safeJson(tokStr)};
  P.WEIGHTS_B64 = "${b64}";
})(window);
</script>`;

const scriptBlock = scripts.map((s) => `<script>\n${s}\n</script>`).join('\n');

let html = tpl
  .replace('<!--PANDA2:STYLE-->', `<style>\n${css}\n</style>`)
  .replace('<!--PANDA2:DATA-->', dataBlock)
  .replace('<!--PANDA2:SCRIPTS-->', scriptBlock);

fs.writeFileSync(outPath, html, 'utf8');
const mb = (Buffer.byteLength(html, 'utf8') / 1e6).toFixed(2);
console.log(`DERLENDİ: ${outPath} (${mb} MB | ham Q4=${(binBuf.length / 1e6).toFixed(2)} MB | base64=${(b64.length / 1e6).toFixed(2)} MB)`);
