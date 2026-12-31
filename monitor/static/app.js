(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const MOTOR_NAMES = ['d_yaw', 'd_pitch', 'move_fb', 'move_lr', 'jump', 'sneak', 'attack', 'use'];
  const FE_SERIES = [
    { key: 'free_energy_ext', label: 'FE_ext', color: '#38bdf8' },
    { key: 'free_energy_intero', label: 'FE_intero', color: '#f43f5e' },
    { key: 'free_energy_hier', label: 'FE_hier', color: '#f59e0b' },
    { key: 'modulator_surprise', label: 'Modulator', color: '#a78bfa' },
  ];
  const MEM_SERIES = [
    { key: 'fast_weight_delta_l', label: 'dW_fast_L', color: '#34d399' },
    { key: 'fast_weight_delta_h', label: 'dW_fast_H', color: '#38bdf8' },
    { key: 'slow_weight_delta', label: 'dW_slow', color: '#fbbf24' },
  ];

  const imgCache = {
    real_fovea: { src: null, img: new Image(), ready: false },
    real_periph: { src: null, img: new Image(), ready: false },
    dream_fovea: { src: null, img: new Image(), ready: false },
    dream_periph: { src: null, img: new Image(), ready: false },
  };

  function updateImageSlot(key, dataUri) {
    const slot = imgCache[key];
    if (!dataUri) {
      slot.src = null;
      slot.ready = false;
      return;
    }
    if (slot.src === dataUri) return;
    slot.src = dataUri;
    const img = new Image();
    img.onload = () => {
      slot.img = img;
      slot.ready = true;
    };
    img.src = dataUri;
  }

  function drawVisionPane(canvasId, foveaSlot, periphSlot, isDream, isRealPane) {
    const c = $(canvasId);
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    ctx.fillStyle = '#070a0f';
    ctx.fillRect(0, 0, W, H);

    if (isRealPane && isDream) {
      ctx.fillStyle = '#141326';
      ctx.fillRect(8, 8, W - 16, H - 16);
      ctx.strokeStyle = '#4c3a7a';
      ctx.strokeRect(8.5, 8.5, W - 17, H - 17);
      ctx.fillStyle = '#c4b5fd';
      ctx.font = 'bold 14px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('SENSORY DEPRIVED — SPONTANEOUS DREAMING', W / 2, H / 2 - 8);
      ctx.fillStyle = '#8a9bb5';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText('Slow weight consolidation active (5Hz MCPC)', W / 2, H / 2 + 14);
      ctx.textAlign = 'left';
      return;
    }

    // Left square: Fovea (192x192); Right rect: Periphery (16:9)
    const fovBox = 186;
    const fx = 14, fy = 22;
    const px = fx + fovBox + 18, py = 36, pw = W - px - 14, ph = Math.round(pw * 9 / 16);

    ctx.imageSmoothingEnabled = !isRealPane;
    ctx.strokeStyle = '#233046';
    ctx.strokeRect(fx - 1, fy - 1, fovBox + 2, fovBox + 2);
    if (foveaSlot.ready) {
      ctx.drawImage(foveaSlot.img, fx, fy, fovBox, fovBox);
    } else {
      ctx.fillStyle = '#121926';
      ctx.fillRect(fx, fy, fovBox, fovBox);
      ctx.fillStyle = '#64748b';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText('waiting...', fx + 58, fy + 96);
    }

    ctx.strokeRect(px - 1, py - 1, pw + 2, ph + 2);
    if (periphSlot.ready) {
      ctx.drawImage(periphSlot.img, px, py, pw, ph);
    } else {
      ctx.fillStyle = '#121926';
      ctx.fillRect(px, py, pw, ph);
      ctx.fillStyle = '#64748b';
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillText('waiting...', px + 110, py + ph / 2);
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillText(isRealPane ? 'FOVEA (center crop)' : 'DREAM FOVEA', fx, 15);
    ctx.fillText(isRealPane ? 'PERIPHERY (16:9 wide)' : 'DREAM PERIPHERY', px, 28);
  }

  function drawLineChart(canvasId, legendId, history, series) {
    const c = $(canvasId);
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    const padL = 48, padR = 12, padT = 12, padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    ctx.fillStyle = '#070a0f';
    ctx.fillRect(0, 0, W, H);

    let maxVal = 1e-5;
    let minVal = 0;
    for (let i = 0; i < history.length; i++) {
      const row = history[i];
      for (let s = 0; s < series.length; s++) {
        const v = Number(row[series[s].key] || 0);
        if (Number.isFinite(v)) {
          if (v > maxVal) maxVal = v;
          if (v < minVal) minVal = v;
        }
      }
    }
    maxVal = maxVal * 1.12;
    const span = Math.max(1e-6, maxVal - minVal);

    // Grid
    ctx.strokeStyle = '#182233';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#64748b';
    ctx.font = '10px ui-monospace, monospace';
    for (let g = 0; g <= 4; g++) {
      const y = padT + (plotH * g) / 4;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      const val = maxVal - (span * g) / 4;
      ctx.fillText(val.toFixed(val >= 1 ? 2 : 4), 4, y + 3);
    }

    if (history.length >= 2) {
      for (let s = 0; s < series.length; s++) {
        const ser = series[s];
        ctx.strokeStyle = ser.color;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        for (let i = 0; i < history.length; i++) {
          const v = Number(history[i][ser.key] || 0);
          const x = padL + (plotW * i) / Math.max(1, history.length - 1);
          const y = padT + plotH * (1 - (v - minVal) / span);
          if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
    }

    const last = history.length ? history[history.length - 1] : {};
    $(legendId).innerHTML = series.map((ser) => {
      const v = Number(last[ser.key] || 0);
      return `<span class="legend-item mono"><span class="swatch" style="background:${ser.color}"></span>${ser.label}: ${v.toFixed(4)}</span>`;
    }).join('');
  }

  function drawZhTrajectory(trail, isDream) {
    const c = $('canvas-zh');
    const ctx = c.getContext('2d');
    const W = c.width, H = c.height;
    ctx.fillStyle = '#070a0f';
    ctx.fillRect(0, 0, W, H);

    // Axes
    ctx.strokeStyle = '#182233';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(W / 2, 10); ctx.lineTo(W / 2, H - 10);
    ctx.moveTo(10, H / 2); ctx.lineTo(W - 10, H / 2);
    ctx.stroke();

    if (!trail || trail.length === 0) return;
    let maxAbs = 0.05;
    for (let i = 0; i < trail.length; i++) {
      maxAbs = Math.max(maxAbs, Math.abs(trail[i][0]), Math.abs(trail[i][1]));
    }
    const scale = Math.min(W, H) * 0.42 / maxAbs;
    const cx = W / 2, cy = H / 2;

    for (let i = 1; i < trail.length; i++) {
      const t = i / trail.length;
      const p0 = trail[i - 1], p1 = trail[i];
      ctx.strokeStyle = isDream
        ? `rgba(167, 139, 250, ${(0.12 + 0.85 * t).toFixed(2)})`
        : `rgba(56, 189, 248, ${(0.12 + 0.85 * t).toFixed(2)})`;
      ctx.lineWidth = 1.0 + 1.5 * t;
      ctx.beginPath();
      ctx.moveTo(cx + p0[0] * scale, cy - p0[1] * scale);
      ctx.lineTo(cx + p1[0] * scale, cy - p1[1] * scale);
      ctx.stroke();
    }

    const cur = trail[trail.length - 1];
    const px = cx + cur[0] * scale, py = cy - cur[1] * scale;
    ctx.fillStyle = isDream ? '#c4b5fd' : '#34d399';
    ctx.beginPath();
    ctx.arc(px, py, 4.5, 0, Math.PI * 2);
    ctx.fill();
    $('zh-coord').textContent = `(${cur[0].toFixed(3)}, ${cur[1].toFixed(3)}) | scale +/-${maxAbs.toFixed(2)}`;
  }

  function renderMotors(motor) {
    const vals = Array.isArray(motor) && motor.length === 8 ? motor : [0,0,0,0,0,0,0,0];
    $('motor-bars').innerHTML = MOTOR_NAMES.map((name, idx) => {
      const v = Math.max(-1, Math.min(1, Number(vals[idx] || 0)));
      const signed = idx < 4;
      let leftPct = 0, widthPct = 0;
      if (signed) {
        if (v >= 0) { leftPct = 50; widthPct = v * 50; }
        else { leftPct = 50 + v * 50; widthPct = -v * 50; }
      } else {
        leftPct = 0; widthPct = Math.max(0, v) * 100;
      }
      return `<div class="motor-row mono"><span class="motor-name">${name}</span>` +
        `<div class="motor-track"><div class="motor-fill" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%"></div></div>` +
        `<span class="motor-val">${v.toFixed(2)}</span></div>`;
    }).join('');
  }

  function renderSnapshot(snap) {
    if (!snap || !snap.latest) return;
    const lat = snap.latest;
    const meta = snap.meta || {};
    const ws = snap.world_speed || {};
    const isDream = Boolean(lat.is_dreaming);

    $('m-tick').textContent = Number(lat.tick || 0).toLocaleString();
    $('m-speed').textContent = ws.label || `${Number(ws.multiplier || 1).toFixed(1)}x (${Math.round(ws.target_tps || 20)} TPS)`;
    $('m-tps').textContent = Number(lat.measured_tps || 0).toFixed(1);
    $('m-step').textContent = `${Number(lat.step_ms || 0).toFixed(2)} ms`;
    $('m-retina').textContent = meta.render_resolution || '1280x720';

    const badge = $('state-badge');
    badge.textContent = isDream ? 'DREAMING' : 'AWAKE';
    badge.className = 'pill ' + (isDream ? 'pill-dream' : 'pill-awake');
    $('conn-dot').className = 'dot ' + (isDream ? 'dream' : 'ok');
    $('amnesia-badge').classList.toggle('hidden', !meta.ablation_amnesia);
    $('vision-sub').textContent = `${meta.retina_mode || 'v1_prewired'} | ${meta.device || 'cuda:0'} | ${meta.dtype || 'float32'} | client=${meta.client_connected ? 'ONLINE' : 'OFFLINE'}`;

    $('h-spl').textContent = `${(Number(lat.sparsity_l || 0) * 100).toFixed(2)}%`;
    $('h-sph').textContent = `${(Number(lat.sparsity_h || 0) * 100).toFixed(2)}%`;
    const dl = Number(lat.dead_neurons_l || 0), dh = Number(lat.dead_neurons_h || 0);
    const deadEl = $('h-dead');
    deadEl.textContent = `${dl} / ${dh}`;
    deadEl.className = 'v mono ' + ((dl === 0 && dh === 0) ? 'ok-text' : 'bad-text');
    $('h-norm').textContent = Number(lat.max_weight_norm || 0).toFixed(3);
    $('h-ent').textContent = Number(lat.cortical_entropy || 0).toFixed(3);
    const players = Array.isArray(ws.online_players) && ws.online_players.length ? ws.online_players.join(', ') : (meta.client_connected ? 'LivingBrain' : 'none');
    $('h-players').textContent = players;
    $('ckpt-info').textContent = `ckpts: ${meta.checkpoint_saves || 0} (last @${meta.last_checkpoint_tick || 0})`;

    const imgs = snap.images || {};
    updateImageSlot('real_fovea', imgs.real_fovea);
    updateImageSlot('real_periph', imgs.real_periph);
    updateImageSlot('dream_fovea', imgs.dream_fovea);
    updateImageSlot('dream_periph', imgs.dream_periph);

    drawVisionPane('canvas-real', imgCache.real_fovea, imgCache.real_periph, isDream, true);
    drawVisionPane('canvas-dream', imgCache.dream_fovea, imgCache.dream_periph, isDream, false);
    drawLineChart('canvas-fe', 'fe-legend', snap.history || [], FE_SERIES);
    drawLineChart('canvas-mem', 'mem-legend', snap.history || [], MEM_SERIES);
    drawZhTrajectory(snap.zh_trail || [], isDream);
    renderMotors(lat.motor);
    renderVocalAndWater(lat, snap.vocal_events || []);
  }

  function renderVocalAndWater(lat, events) {
    const gate = Number(lat.speak_gate || 0);
    const inWater = Number(lat.in_water || 0) > 0.5;
    const airPct = Math.round(Math.max(0, Math.min(1, Number(lat.air_level ?? 1))) * 100);
    const heard = Array.isArray(lat.heard_words) && lat.heard_words.length ? lat.heard_words.join(" ") : "-";
    if ($("v-gate")) $("v-gate").textContent = gate.toFixed(3);
    if ($("v-heard")) $("v-heard").textContent = heard;
    if ($("v-water")) {
      const el = $("v-water");
      el.textContent = `${inWater ? "IN WATER" : "DRY"} / ${airPct}%`;
      el.className = "v mono " + (inWater && airPct < 70 ? "bad-text" : "ok-text");
    }
    if ($("vocal-sub")) {
      $("vocal-sub").textContent = `gate=${gate.toFixed(3)} | air=${airPct}% | ${inWater ? "swimming" : "dry"}`;
    }
    const logEl = $("vocal-log");
    if (logEl) {
      if (!events.length) {
        logEl.textContent = "（静默观察中 — 等待发声或同伴呼唤）";
      } else {
        const recent = events.slice(-10).reverse();
        logEl.innerHTML = recent.map((ev) => {
          const tag = ev.role === "spoken" ? "[LivingBrain 说]" : "[耳朵 听]";
          const cls = ev.role === "spoken" ? "v-spoken" : "v-heard";
          const safeTxt = String(ev.text || "").replace(/</g, "&lt;");
          return `<div class="vocal-row"><span class="${cls}">${tag}</span> <span>${safeTxt}</span> <span class="v-meta">t=${ev.tick} g=${Number(ev.gate || 0).toFixed(2)}</span></div>`;
        }).join("");
      }
    }
  }

  async function pollOnce() {
    try {
      const res = await fetch('/api/snapshot', { cache: 'no-store' });
      if (res.ok) {
        renderSnapshot(await res.json());
      }
    } catch (_err) {}
  }

  function startStream() {
    pollOnce();
    if (typeof EventSource !== 'undefined') {
      const es = new EventSource('/api/events');
      es.addEventListener('snapshot', (ev) => {
        try {
          renderSnapshot(JSON.parse(ev.data));
          $('stream-status').textContent = 'SSE live (read-only)';
        } catch (_err) {}
      });
      es.onerror = () => {
        $('stream-status').textContent = 'SSE reconnecting (polling fallback)';
      };
    }
    setInterval(pollOnce, 2000);
  }

  startStream();
})();
