(function () {
  const stateCard = document.getElementById("stateCard");
  const speedEl = document.getElementById("speed");
  const rangeEl = document.getElementById("range");
  const reqEl = document.getElementById("req");
  const marginEl = document.getElementById("margin");
  const ttcEl = document.getElementById("ttc");
  const latBody = document.querySelector("#latTable tbody");
  const fpsIn = document.getElementById("fpsIn");
  const fpsOut = document.getElementById("fpsOut");
  const dropped = document.getElementById("dropped");
  const gpuCard = document.getElementById("gpuCard");
  const clientCard = document.getElementById("clientCard");
  const gtCard = document.getElementById("gtCard");
  const adverseBtn = document.getElementById("adverseBtn");
  const gapChart = document.getElementById("gapChart");
  const latChart = document.getElementById("latChart");
  const laneStateEl = document.getElementById("laneState");
  const laneMarkLEl = document.getElementById("laneMarkL");
  const laneMarkREl = document.getElementById("laneMarkR");
  const laneLastEvtEl = document.getElementById("laneLastEvt");
  const laneEventListEl = document.getElementById("laneEventList");

  const history = [];
  const WINDOW_S = 60;

  function fmt(v, digits) {
    if (v === null || v === undefined || Number.isNaN(v)) return "-";
    return Number(v).toFixed(digits);
  }

  function setState(state) {
    const s = (state || "UNKNOWN").toUpperCase();
    stateCard.textContent = s;
    stateCard.className = "state " + (
      s === "SAFE" ? "safe" :
      s === "TOO_CLOSE" ? "too_close" :
      s === "UNKNOWN" ? "unknown" :
      s === "UNCERTAIN" ? "uncertain" : "other"
    );
  }

  function pushHist(m) {
    const t = Date.now() / 1000;
    const gap = m.gap || {};
    const e2e = (m.server_e2e_latency_ms || m.e2e_latency_ms || {}).p50;
    history.push({ t: t, range: gap.range_m, req: gap.required_gap_m, e2e: e2e });
    while (history.length && t - history[0].t > WINDOW_S) history.shift();
  }

  function drawSeries(canvas, seriesList, colors, yLabel) {
    const ctx = canvas.getContext("2d");
    const w = canvas.width, h = canvas.height;
    const padL = 36, padB = 22, padT = 8, padR = 8;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1016";
    ctx.fillRect(0, 0, w, h);
    let ymin = Infinity, ymax = -Infinity;
    seriesList.forEach((s) => s.forEach((v) => {
      if (v == null) return;
      ymin = Math.min(ymin, v);
      ymax = Math.max(ymax, v);
    }));
    ctx.fillStyle = "#8aa0b5";
    ctx.font = "10px sans-serif";
    if (!isFinite(ymin) || !isFinite(ymax)) {
      ctx.fillText("last 60 s", padL, h - 6);
      if (yLabel) ctx.fillText(yLabel, 4, 12);
      return;
    }
    if (ymin === ymax) { ymin -= 1; ymax += 1; }
    const n = history.length;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    ctx.strokeStyle = "#2a3644";
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, h - padB);
    ctx.lineTo(w - padR, h - padB);
    ctx.stroke();
    ctx.fillText(fmt(ymax, 1), 2, padT + 8);
    ctx.fillText(fmt(ymin, 1), 2, h - padB);
    ctx.fillText("last 60 s", padL, h - 6);
    if (yLabel) ctx.fillText(yLabel, padL + 2, padT + 10);
    if (n < 2) return;
    seriesList.forEach((series, si) => {
      ctx.strokeStyle = colors[si];
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        const v = series[i];
        if (v == null) continue;
        const x = padL + (i / (n - 1)) * plotW;
        const y = padT + plotH - ((v - ymin) / (ymax - ymin)) * plotH;
        if (!started) { ctx.moveTo(x, y); started = true; }
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
  }

  function render(m) {
    const gap = m.gap || {};
    setState(gap.state);
    const sig = gap.speed_sigma_kmh;
    speedEl.textContent = gap.speed_kmh == null ? "-" :
      (fmt(gap.speed_kmh, 1) + (sig != null ? (" +/- " + fmt(sig, 1)) : "") + " km/h (" + (gap.speed_source || "?") + ")");
    const rsig = gap.range_sigma_m;
    rangeEl.textContent = gap.range_m == null ? "-" :
      (fmt(gap.range_m, 1) + (rsig != null ? (" +/- " + fmt(rsig, 1)) : "") + " m");
    reqEl.textContent = gap.required_gap_m == null ? "-" : fmt(gap.required_gap_m, 1) + " m";
    marginEl.textContent = gap.margin_m == null ? "-" : fmt(gap.margin_m, 1) + " m";
    ttcEl.textContent = gap.ttc_s == null ? "-" : fmt(gap.ttc_s, 2) + " s";
    fpsIn.textContent = fmt(m.fps_in, 1);
    fpsOut.textContent = fmt(m.fps_out, 1);
    dropped.textContent = String(m.dropped_frames || 0);
    latBody.innerHTML = "";
    const stage = m.stage_ms || {};
    Object.keys(stage).sort().forEach((k) => {
      const tr = document.createElement("tr");
      tr.innerHTML = "<td>" + k + "</td><td>" + fmt(stage[k].p50, 1) + "</td><td>" + fmt(stage[k].p95, 1) + "</td>";
      latBody.appendChild(tr);
    });
    const e2e = m.server_e2e_latency_ms || m.e2e_latency_ms || {};
    const tr = document.createElement("tr");
    tr.innerHTML = "<td>server_e2e</td><td>" + fmt(e2e.p50, 1) + "</td><td>" + fmt(e2e.p95, 1) + "</td>";
    latBody.appendChild(tr);
    const g = m.gpu;
    gpuCard.textContent = g ? ("GPU: " + g.name + " · " + fmt(g.util_pct, 0) + "% · " +
      fmt(g.mem_used_mb, 0) + "/" + fmt(g.mem_total_mb, 0) + " MB · " + fmt(g.temp_c, 0) + " C") : "GPU: unavailable";
    const c = m.client || {};
    const fpsHint = c.fps_hint != null ? c.fps_hint : "-";
    clientCard.textContent = "Client: device=" + (c.device || "?") +
      " · source=" + (c.source || "?") +
      " · fps=" + fpsHint +
      " · " + (c.connected ? "connected" : "disconnected");
    const gt = m.gt;
    if (gt && (gt.gt_gap_m != null || gt.gt_speed_mps != null)) {
      gtCard.hidden = false;
      const bits = [];
      if (gt.gt_gap_m != null) bits.push("gap " + fmt(gt.gt_gap_m, 1) + " m");
      if (gt.gt_speed_mps != null) bits.push("speed " + fmt(gt.gt_speed_mps * 3.6, 0) + " km/h");
      gtCard.textContent = "GT: " + bits.join(" · ");
    } else {
      gtCard.hidden = true;
    }
    adverseBtn.textContent = "Adverse: " + (m.adverse ? "ON" : "OFF");
    renderLane(m);
    pushHist(m);
    drawSeries(gapChart, [history.map((h) => h.range), history.map((h) => h.req)], ["#5dade2", "#f5b041"], "m");
    drawSeries(latChart, [history.map((h) => h.e2e)], ["#58d68d"], "ms");
  }

  function fmtMarking(mk) {
    if (!mk || mk.type == null) return "-";
    let s = mk.type;
    if (mk.multiplicity) s += "/" + mk.multiplicity;
    if (mk.color) s += " " + mk.color;
    return s;
  }

  function renderLane(m) {
    const lev = m.lane_events_live || {};
    laneStateEl.textContent = lev.position_state || "-";
    laneMarkLEl.textContent = fmtMarking(lev.marking_left);
    laneMarkREl.textContent = fmtMarking(lev.marking_right);
    const le = lev.last_event;
    laneLastEvtEl.textContent = le ? le.type + " @" + (le.timestamp_ns / 1e9).toFixed(1) + "s" : "-";
    if (laneEventListEl) {
      laneEventListEl.innerHTML = "";
      const evts = (lev.events || []).slice().reverse().slice(0, 10);
      evts.forEach((ev) => {
        const d = document.createElement("div");
        d.className = "event-item";
        d.textContent = ev.type + " @ " + (ev.timestamp_ns / 1e9).toFixed(2) + "s";
        laneEventListEl.appendChild(d);
      });
    }
  }

  adverseBtn.addEventListener("click", () => {
    const on = adverseBtn.textContent.indexOf("ON") >= 0 ? "0" : "1";
    fetch("/api/adverse?on=" + on, { method: "POST" }).then((r) => r.json()).then((j) => {
      adverseBtn.textContent = "Adverse: " + (j.adverse ? "ON" : "OFF");
    }).catch(() => {});
  });

  const es = new EventSource("/events");
  es.onmessage = (ev) => {
    try { render(JSON.parse(ev.data)); } catch (e) {}
  };
})();
