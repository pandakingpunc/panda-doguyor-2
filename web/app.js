// Panda2.App — Sohbet orkestrasyonu, canlı 3B Beyin bağlantısı ve token olasılık göstergesi.
// Tek dosya (file:// ve GitHub Pages) uyumlu; kare bütçeli asenkron token akışıyla 3B beyin hiç donmaz.
(function (root) {
  'use strict';
  const Panda2 = (root.Panda2 = root.Panda2 || {});
  if (typeof document === 'undefined') return;

  const $ = (id) => document.getElementById(id);

  let tok = null;
  let eng = null;
  let brain = null;

  const history = []; // [{ role: 'user'|'assistant', text }]
  let busy = false;
  let abortGen = false;
  let temperature = 0.45;

  function nf(n, d) {
    return Number(n).toFixed(d || 0).replace('.', ',');
  }

  function setStatus(text, isBusy) {
    $('status-text').textContent = text;
    $('status-dot').classList.toggle('busy', !!isBusy);
    const btn = $('send-btn');
    btn.textContent = isBusy ? 'Dur' : 'Gönder';
    btn.classList.toggle('stop', !!isBusy);
    if (brain) brain.generating = !!isBusy;
  }

  function addMessageEl(role, text, footText) {
    const log = $('chat-log');
    const div = document.createElement('div');
    div.className = 'msg ' + role;
    const meta = document.createElement('span');
    meta.className = 'msg-meta';
    meta.textContent = role === 'user' ? 'Sen' : 'Panda 2';
    const body = document.createElement('span');
    body.className = 'msg-body';
    body.textContent = text;
    div.appendChild(meta);
    div.appendChild(body);
    if (footText) {
      const foot = document.createElement('span');
      foot.className = 'msg-foot';
      foot.textContent = footText;
      div.appendChild(foot);
    }
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return { div, body };
  }

  function renderProbs(trace) {
    if (!trace || !tok) return;
    const box = $('prob-list');
    let html = '';
    for (let i = 0; i < 5; i++) {
      const id = trace.topIds[i];
      const p = trace.topProbs[i] || 0;
      const pct = (p * 100).toFixed(1).replace('.', ',') + '%';
      const lbl = tok.tokenLabel(id)
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
      html += `<div class="prob-item">` +
        `<span class="prob-tok">${lbl}</span>` +
        `<div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${Math.max(1, Math.min(100, p * 100)).toFixed(1)}%"></div></div>` +
        `<span class="prob-pct">${pct}</span></div>`;
    }
    box.innerHTML = html;
  }

  function buildPromptIds(hist) {
    // Bağlam bütçesine sığacak kadar en son turları al (T=512, yanıta 140 token yer bırak)
    const maxPrompt = eng.T - 140;
    const turns = [];
    let total = 2; // BOS + son ASSISTANT
    for (let i = hist.length - 1; i >= 0; i--) {
      const h = hist[i];
      const roleId = h.role === 'user' ? tok.USER : tok.ASSISTANT;
      const ids = [roleId, ...tok.encode(h.text), tok.END];
      if (turns.length > 0 && total + ids.length > maxPrompt) break;
      turns.unshift(ids);
      total += ids.length;
    }
    const out = [tok.BOS];
    for (const t of turns) for (let i = 0; i < t.length; i++) out.push(t[i]);
    out.push(tok.ASSISTANT);
    return out;
  }

  const sleepFrame = () => new Promise((r) => setTimeout(r, 0));

  async function generateReply() {
    if (!eng || !tok) return;
    busy = true;
    abortGen = false;
    setStatus('Nöronlar ısınıyor...', true);

    const promptIds = buildPromptIds(history);
    const ui = addMessageEl('assistant', '...');
    const log = $('chat-log');

    // Prefill'i 16'lık dilimlerle yap ki 3B beyin takılmasın
    eng.reset();
    for (let i = 0; i < promptIds.length; i++) {
      const isLast = i === promptIds.length - 1;
      eng.step(promptIds[i], isLast, isLast);
      if ((i & 7) === 7 && !isLast) {
        if (abortGen) break;
        await sleepFrame();
      }
    }
    if (abortGen) {
      ui.body.textContent = '(durduruldu)';
      busy = false;
      setStatus('Durduruldu', false);
      return;
    }

    if (brain) brain.pushTrace(eng.trace);
    renderProbs(eng.trace);
    $('ctx-meter').textContent = `bağlam ${eng.pos}/${eng.T}`;
    setStatus('Konuşuyor...', true);

    const genIds = [];
    const maxNew = 136;
    const t0 = performance.now();
    let curLogits = eng.logits;

    for (let step = 0; step < maxNew; step++) {
      if (abortGen) break;
      const nextId = Panda2.sampleLogits(
        curLogits,
        { temperature, topK: 30, topP: 0.85, repetitionPenalty: 1.15 },
        genIds
      );
      if (nextId === tok.END || nextId === tok.EOS || nextId === tok.USER || nextId === tok.BOS) {
        break;
      }
      genIds.push(nextId);
      const txt = tok.decode(genIds, true);
      ui.body.textContent = txt || '...';
      log.scrollTop = log.scrollHeight;

      const dtSec = Math.max((performance.now() - t0) / 1000, 0.001);
      $('stat-tps').textContent = nf(genIds.length / dtSec, 1);

      if (step + 1 < maxNew && eng.pos < eng.T - 1) {
        curLogits = eng.step(nextId, true, true);
        if (brain) brain.pushTrace(eng.trace);
        renderProbs(eng.trace);
        $('ctx-meter').textContent = `bağlam ${eng.pos}/${eng.T}`;
      }
      // Her tokenda UI & 3B WebGL2 karesine nefes ver
      await sleepFrame();
    }

    const finalText = tok.decode(genIds, true).trim() || '...bambu düşünürken dalmışım, bir daha sor!';
    ui.body.textContent = finalText;
    const elapsed = (performance.now() - t0) / 1000;
    const tps = genIds.length / Math.max(elapsed, 0.001);
    const foot = document.createElement('span');
    foot.className = 'msg-foot';
    foot.textContent = `${genIds.length} tok · ${nf(elapsed, 2)} sn · ${nf(tps, 1)} tok/sn`;
    ui.div.appendChild(foot);
    log.scrollTop = log.scrollHeight;

    history.push({ role: 'assistant', text: finalText });
    busy = false;
    setStatus('Hazır · bambu arıyor', false);
  }

  async function sendUserMessage(text) {
    const clean = text.trim();
    if (!clean) return;
    if (busy) {
      abortGen = true;
      return;
    }
    history.push({ role: 'user', text: clean });
    addMessageEl('user', clean);
    $('chips').style.display = 'none';
    await generateReply();
  }

  function clearChat() {
    if (busy) { abortGen = true; return; }
    history.length = 0;
    $('chat-log').innerHTML = '';
    $('chips').style.display = 'flex';
    if (eng) eng.reset();
    $('ctx-meter').textContent = `bağlam 0/${eng ? eng.T : 512}`;
    addMessageEl('assistant', 'Selam! Ben Panda Doğuyor 2. 13 milyon nöronum 4-bit sıkıştırılmış halde bu sekmede yaşıyor. İnternetim yok, ciddi iş bekleme; sor bakalım ne konuşuyoruz?');
  }

  async function boot() {
    const meta = Panda2.META;
    const tokData = Panda2.TOKENIZER;
    const b64 = Panda2.WEIGHTS_B64;

    $('splash-msg').textContent = 'ByteLevel Türkçe BPE + 4-bit ağırlıklar çözülüyor...';
    await new Promise((r) => setTimeout(r, 30));

    tok = new Panda2.BPETokenizer(tokData);
    eng = new Panda2.Engine(meta, b64);

    const paramsM = (meta.params / 1e6).toFixed(1).replace('.', ',');
    const mb = (meta.bytes / 1e6).toFixed(1).replace('.', ',');
    $('meta-pill').textContent = `${paramsM}M · Q4 (${mb} MB)`;
    $('stat-layers').textContent = String(meta.cfg.n_layers);

    // 3B Beyin
    const canvas = $('brain-canvas');
    const params = new URLSearchParams(location.search);
    if (params.get('nobrain') !== '1') {
      brain = new Panda2.Brain3D(canvas, { nLayers: meta.cfg.n_layers });
      brain.resize(window.innerWidth, window.innerHeight);
      brain.setSynapses(eng.getSynapsePreview(48));
      window.addEventListener('resize', () => brain.resize(window.innerWidth, window.innerHeight));

      let lastT = performance.now();
      function loop(now) {
        const dt = (now - lastT) / 1000;
        lastT = now;
        brain.render(now / 1000, dt);
        requestAnimationFrame(loop);
      }
      requestAnimationFrame(loop);
    }

    // Kontroller
    $('chat-form').addEventListener('submit', (e) => {
      e.preventDefault();
      if (busy) { abortGen = true; return; }
      const inp = $('chat-input');
      const val = inp.value;
      inp.value = '';
      sendUserMessage(val);
    });

    $('chips').addEventListener('click', (e) => {
      const b = e.target.closest('.chip');
      if (b && b.dataset.q) sendUserMessage(b.dataset.q);
    });

    $('temp-range').addEventListener('input', (e) => {
      temperature = parseFloat(e.target.value);
      $('temp-val').textContent = nf(temperature, 2);
    });

    $('btn-clear').addEventListener('click', clearChat);
    $('btn-regen').addEventListener('click', async () => {
      if (busy || history.length === 0) return;
      if (history[history.length - 1].role === 'assistant') {
        history.pop();
        const log = $('chat-log');
        if (log.lastElementChild) log.removeChild(log.lastElementChild);
      }
      if (history.length > 0 && history[history.length - 1].role === 'user') {
        await generateReply();
      }
    });

    const toggleOpt = (btnId, key) => {
      $(btnId).addEventListener('click', () => {
        if (!brain) return;
        brain.opts[key] = !brain.opts[key];
        $(btnId).classList.toggle('active', brain.opts[key]);
        if (key === 'enabled') $('brain-canvas').style.opacity = brain.opts.enabled ? '1' : '0';
      });
    };
    toggleOpt('btn-syn', 'showSynapses');
    toggleOpt('btn-attn', 'showAttention');
    toggleOpt('btn-rot', 'autoRotate');
    toggleOpt('btn-3d', 'enabled');

    clearChat();
    $('splash').classList.add('hidden');
    window.__panda2Ready = true;
    window.__panda2 = {
      ask: sendUserMessage,
      meta,
      stats: () => ({ pos: eng.pos, params: meta.params, historyLen: history.length }),
    };
  }

  window.addEventListener('DOMContentLoaded', () => {
    boot().catch((err) => {
      $('splash-msg').textContent = 'Başlatma hatası: ' + (err && err.message ? err.message : err);
      console.error(err);
    });
  });
})(typeof window !== 'undefined' ? window : globalThis);
