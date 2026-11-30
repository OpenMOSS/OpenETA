document.addEventListener("DOMContentLoaded", () => {
  /* ==================== 1. MOBILE NAV & COPY BIBTEX ==================== */
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => navLinks.classList.toggle("is-open"));
    navLinks.querySelectorAll("a").forEach((a) =>
      a.addEventListener("click", () => navLinks.classList.remove("is-open"))
    );
  }

  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.innerText);
        const orig = btn.textContent;
        btn.textContent = "Copied!";
        setTimeout(() => (btn.textContent = orig), 1600);
      } catch (_) {
        btn.textContent = "Select & Copy";
      }
    });
  });

  /* ==================== 2. SHARED FLOATING TOOLTIP ==================== */
  const tooltip = document.createElement("div");
  tooltip.className = "eta-tooltip";
  document.body.appendChild(tooltip);

  function bindTooltips(root = document) {
    root.querySelectorAll("[data-tip]").forEach((el) => {
      el.addEventListener("mouseenter", (e) => {
        tooltip.innerHTML = el.dataset.tip;
        tooltip.classList.add("is-show");
        moveTip(e);
      });
      el.addEventListener("mousemove", moveTip);
      el.addEventListener("mouseleave", () => tooltip.classList.remove("is-show"));
    });
  }
  function moveTip(e) {
    const pad = 14;
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = e.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = e.clientY - rect.height - pad;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  /* ==================== 3. DEMO GALLERY FILTERS ==================== */
  const filterBtns = document.querySelectorAll("[data-demo-filter]");
  const demoCards = document.querySelectorAll("[data-demo-category]");
  filterBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const f = btn.dataset.demoFilter;
      filterBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      demoCards.forEach((card) => {
        const cats = (card.dataset.demoCategory || "").split(/\s+/);
        card.classList.toggle("is-hidden", f !== "all" && !cats.includes(f));
      });
    });
  });

  /* ==================== 4. ANIMATED INTERACTIVE ETA WORKFLOW ==================== */
  const wfSteps = [
    {
      pill: "STEP 01 · OBSERVE",
      title: "Multi-View Physical Perception & Proprioception",
      desc: "At every turn, the environment streams synchronized external + wrist RGB-D views and the robot's current Cartesian pose & gripper state directly into the model context—no hand-crafted vision pipeline required.",
      code: `{
  "observation_id": "obs_007",
  "views": ["external_rgbd_512", "wrist_rgbd_512"],
  "tcp_pose_mm": [412.4, -38.1, 248.0],
  "gripper_state": "closed_holding_stem"
}`,
      iclNote: "Dual-System ICL Active: 1 concise real-robot demonstration (keyframes + reference trajectory) is prepended into the task prompt without retraining weights."
    },
    {
      pill: "STEP 02 · DECIDE",
      title: "Visual Grounding & Chain-of-Thought Spatial Planning",
      desc: "ETA0-preview-27B reasons over 3D geometry, depth alignment, and contact constraints in natural Chain-of-Thought—distinguishing true 3D rim alignment from misleading 2D image overlap before proposing the next action.",
      code: `<think>
External view shows the flower stem is now upright (90° rotated),
but front depth indicates the cut tip is still ~18 mm left of the
dark blue vase opening. Let's align directly above rim center
before descending vertically so the stem enters cleanly.
</think>`,
      iclNote: "Dual-System ICL Boost: Upper-level frontier model or human demo anchors the 90° reorientation strategy, cutting redundant exploration turns."
    },
    {
      pill: "STEP 03 · ACT",
      title: "Minimalist Structured Control Primitives (cartesian-effectors)",
      desc: "Instead of fragile task-specific scripts or skill libraries, the model emits one bounded JSON primitive from a unified 5-tool vocabulary shared identically across simulation and real robots (Franka & Piper).",
      code: `{
  "tool": "move",
  "coordinate_frame": "franka_base",
  "position_mm": [468.0, 124.5, 196.0],
  "rotation_vector_deg": [178.2, 4.1, -86.5],
  "gripper": "hold"
}`,
      iclNote: "Same 5 minimal primitives (mark_point, bbox, move, read_pose, finish)—zero extra APIs or fine-tuning required for ICL."
    },
    {
      pill: "STEP 04 · VERIFY",
      title: "Physical Execution, Trusted Receipt & Self-Correction Loop",
      desc: "The low-level controller executes the motion safely and returns a trusted receipt + fresh post-action views. If a grasp slips or alignment is off, the agent observes the discrepancy and autonomously recovers on the next turn.",
      code: `{
  "receipt": "motion_completed",
  "fresh_observation_required": true,
  "visual_check": "stem_inside_vase_and_self_supporting",
  "next_action": { "tool": "finish", "status": "success" }
}`,
      iclNote: "Closed-loop verification ensures the flower remains standing inside the vase after gripper release before calling finish."
    }
  ];

  let wfIdx = 0;
  let wfPlaying = true;
  let wfIcl = false;
  let wfTimer = null;

  const wfNodes = document.querySelectorAll(".wf-node");
  const wfPaths = document.querySelectorAll(".wf-path");
  const wfDots = document.querySelectorAll(".wf-dot-btn");
  const wfPill = document.getElementById("wf-pill");
  const wfTitle = document.getElementById("wf-title");
  const wfDesc = document.getElementById("wf-desc");
  const wfCode = document.getElementById("wf-code");
  const wfIclBox = document.getElementById("wf-icl-note");
  const wfIclPath = document.getElementById("wf-path-icl");
  const wfIclNode = document.getElementById("wf-node-icl");
  const wfPlayBtn = document.getElementById("wf-play-btn");

  function renderWorkflow(idx) {
    wfIdx = idx % 4;
    const s = wfSteps[wfIdx];
    if (wfPill) wfPill.textContent = s.pill;
    if (wfTitle) wfTitle.textContent = s.title;
    if (wfDesc) wfDesc.textContent = s.desc;
    if (wfCode) wfCode.textContent = s.code;
    if (wfIclBox) {
      wfIclBox.textContent = s.iclNote;
      wfIclBox.classList.toggle("is-visible", wfIcl);
    }

    wfNodes.forEach((n) => {
      const si = Number(n.dataset.wfStep);
      if (Number.isNaN(si)) return;
      n.classList.toggle("is-active", si === wfIdx);
      n.classList.toggle("is-done", si < wfIdx);
    });
    wfPaths.forEach((p) => {
      const pi = Number(p.dataset.wfPath);
      if (Number.isNaN(pi)) return;
      p.classList.toggle("is-active", pi === wfIdx);
    });
    wfDots.forEach((d) => {
      d.classList.toggle("is-active", Number(d.dataset.wfStep) === wfIdx);
    });
    if (wfIclPath) wfIclPath.classList.toggle("is-moss", wfIcl);
    if (wfIclNode) wfIclNode.style.opacity = wfIcl ? "1" : "0.35";
  }

  function startWfLoop() {
    clearInterval(wfTimer);
    if (!wfPlaying) return;
    wfTimer = setInterval(() => renderWorkflow(wfIdx + 1), 3400);
  }

  wfNodes.forEach((n) => {
    const si = Number(n.dataset.wfStep);
    if (!Number.isNaN(si)) {
      n.addEventListener("click", () => {
        renderWorkflow(si);
        startWfLoop();
      });
    }
  });
  wfDots.forEach((d) => {
    d.addEventListener("click", () => {
      renderWorkflow(Number(d.dataset.wfStep));
      startWfLoop();
    });
  });
  if (wfPlayBtn) {
    wfPlayBtn.addEventListener("click", () => {
      wfPlaying = !wfPlaying;
      wfPlayBtn.textContent = wfPlaying ? "⏸ Pause Animation" : "▶ Auto-Play Loop";
      wfPlayBtn.classList.toggle("is-active", wfPlaying);
      startWfLoop();
    });
  }
  document.querySelectorAll("[data-wf-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      wfIcl = btn.dataset.wfMode === "icl";
      document.querySelectorAll("[data-wf-mode]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderWorkflow(wfIdx);
    });
  });
  if (wfPill) {
    renderWorkflow(0);
    startWfLoop();
  }

  /* ==================== 5. INTERACTIVE 1,640-TASK PAIRED CHART ==================== */
  const pairedViews = {
    success: {
      subtitle: "Strict identical harness · 1,640 aligned episodes (H200 BF16 TP2, 60-min budget, dynamic 262K output). Higher is better.",
      max: 85,
      ticks: [0, 20, 40, 60, 80],
      unit: "%",
      groups: [
        { label: "LIBERO", sub: "400 tasks", peer: 65.25, ours: 71.75, delta: "+6.50 pp", tipPeer: "MIT PEAR: 261 / 400 (65.25%)", tipOurs: "ETA0-preview-27B: 287 / 400 (71.75%) · +6.50 pp" },
        { label: "LIBERO-Pro", sub: "1,000 tasks", peer: 59.60, ours: 67.20, delta: "+7.60 pp", tipPeer: "MIT PEAR: 596 / 1,000 (59.60%)", tipOurs: "ETA0-preview-27B: 672 / 1,000 (67.20%) · +7.60 pp" },
        { label: "RoboCasa", sub: "240 tasks", peer: 29.58, ours: 39.58, delta: "+10.00 pp", tipPeer: "MIT PEAR: 71 / 240 (29.58%)", tipOurs: "ETA0-preview-27B: 95 / 240 (39.58%) · +10.00 pp" },
        { label: "1,640 Total", sub: "Full suite", peer: 56.59, ours: 64.27, delta: "+7.68 pp", tipPeer: "MIT PEAR: 928 / 1,640 (56.59%)", tipOurs: "ETA0-preview-27B: 1,054 / 1,640 (64.27%) · +126 tasks" }
      ]
    },
    time: {
      subtitle: "Cumulative active task time across all 1,640 tasks (including 60-min timeouts). Lower is faster.",
      max: 60,
      ticks: [0, 15, 30, 45, 60],
      unit: "m",
      groups: [
        { label: "LIBERO", sub: "400 tasks", peer: 31.44, ours: 28.54, delta: "-9.23%", tipPeer: "MIT PEAR avg active time: 31.44 min", tipOurs: "ETA0-preview-27B avg active time: 28.54 min (-9.23% faster)" },
        { label: "LIBERO-Pro", sub: "1,000 tasks", peer: 33.77, ours: 31.30, delta: "-7.32%", tipPeer: "MIT PEAR avg active time: 33.77 min", tipOurs: "ETA0-preview-27B avg active time: 31.30 min (-7.32% faster)" },
        { label: "RoboCasa", sub: "240 tasks", peer: 49.92, ours: 46.30, delta: "-7.25%", tipPeer: "MIT PEAR avg active time: 49.92 min", tipOurs: "ETA0-preview-27B avg active time: 46.30 min (-7.25% faster)" },
        { label: "1,640 Total", sub: "Full suite", peer: 35.57, ours: 32.82, delta: "-7.72%", tipPeer: "MIT PEAR overall avg: 35.57 min", tipOurs: "ETA0-preview-27B overall avg: 32.82 min (-7.72% faster)" }
      ]
    },
    clean: {
      subtitle: "Sensitivity check excluding any episode with snapshot recovery (1,421 strictly clean paired tasks) vs. full 1,640 suite.",
      max: 85,
      ticks: [0, 20, 40, 60, 80],
      unit: "%",
      groups: [
        { label: "Full Suite", sub: "1,640 tasks", peer: 56.59, ours: 64.27, delta: "+7.68 pp", tipPeer: "MIT PEAR: 928 / 1,640 (56.59%)", tipOurs: "ETA0-preview-27B: 1,054 / 1,640 (64.27%)" },
        { label: "Zero-Recovery Clean", sub: "1,421 aligned tasks", peer: 59.61, ours: 68.12, delta: "+8.52 pp", tipPeer: "MIT PEAR: 847 / 1,421 (59.61%)", tipOurs: "ETA0-preview-27B: 968 / 1,421 (68.12%) · Advantage widens to +8.52 pp!" }
      ]
    },
    cosolved: {
      subtitle: "Active time on the exact 727 zero-recovery tasks solved by BOTH models. Lower is faster (RoboCasa: ETA0 is 16.79% faster).",
      max: 30,
      ticks: [0, 10, 20, 30],
      unit: "m",
      groups: [
        { label: "LIBERO", sub: "210 co-solved", peer: 15.48, ours: 15.54, delta: "~Tie", tipPeer: "MIT PEAR: 15.48 min", tipOurs: "ETA0-preview-27B: 15.54 min (virtually tied)" },
        { label: "LIBERO-Pro", sub: "477 co-solved", peer: 14.67, ours: 15.78, delta: "+7.0%", tipPeer: "MIT PEAR: 14.67 min (-7.04% shorter)", tipOurs: "ETA0-preview-27B: 15.78 min" },
        { label: "RoboCasa", sub: "40 co-solved", peer: 24.08, ours: 20.03, delta: "-16.8%", tipPeer: "MIT PEAR: 24.08 min", tipOurs: "ETA0-preview-27B: 20.03 min (-16.79% faster!)" },
        { label: "727 Total", sub: "All co-solved", peer: 15.42, ours: 15.94, delta: "+0.52m", tipPeer: "MIT PEAR: 15.42 min", tipOurs: "ETA0-preview-27B: 15.94 min (comparable)" }
      ]
    },
    tps: {
      subtitle: "Unified ~10s vLLM non-zero output throughput per TP2 replica (tokens/s). PEAR pairs official PEAR-DFlash2; ETA0 wins +126 tasks despite lower raw TPS.",
      max: 300,
      ticks: [0, 100, 200, 300],
      unit: "",
      groups: [
        { label: "LIBERO", sub: "Bench window", peer: 250.05, ours: 206.42, delta: "206 tps", tipPeer: "PEAR + official PEAR-DFlash2: 250.05 tps/TP2", tipOurs: "ETA0 + Step2500 Draft: 206.42 tps/TP2" },
        { label: "LIBERO-Pro", sub: "Bench window", peer: 256.81, ours: 206.79, delta: "207 tps", tipPeer: "PEAR + official PEAR-DFlash2: 256.81 tps/TP2", tipOurs: "ETA0 + Step2500 Draft: 206.79 tps/TP2" },
        { label: "RoboCasa", sub: "Bench window", peer: 240.29, ours: 204.66, delta: "205 tps", tipPeer: "PEAR + official PEAR-DFlash2: 240.29 tps/TP2", tipOurs: "ETA0 + Step2500 Draft: 204.66 tps/TP2" },
        { label: "All Non-Zero", sub: "161K samples", peer: 261.66, ours: 206.14, delta: "206 tps", tipPeer: "PEAR all non-zero windows: 261.66 tps/TP2", tipOurs: "ETA0 all non-zero windows: 206.14 tps/TP2" }
      ]
    }
  };

  const pairedRoot = document.getElementById("paired-chart");
  const pairedSub = document.getElementById("paired-sub");

  function renderPairedChart(key) {
    const cfg = pairedViews[key];
    if (!pairedRoot || !cfg) return;
    if (pairedSub) pairedSub.textContent = cfg.subtitle;

    const hlines = cfg.ticks
      .map((t) => {
        const pct = (t / cfg.max) * 100;
        return `<div class="vbar-hline" style="bottom:${pct}%"><span>${t}${cfg.unit}</span></div>`;
      })
      .join("");

    const groupsHtml = cfg.groups
      .map((g) => {
        const hp = Math.min(100, (g.peer / cfg.max) * 100);
        const ho = Math.min(100, (g.ours / cfg.max) * 100);
        const vp = cfg.unit === "" ? g.peer.toFixed(1) : `${g.peer.toFixed(2)}${cfg.unit}`;
        const vo = cfg.unit === "" ? g.ours.toFixed(1) : `${g.ours.toFixed(2)}${cfg.unit}`;
        return `
          <div class="vbar-group">
            <div class="vbar-pair">
              <div class="vbar-col">
                <span class="vbar-val is-peer">${vp}</span>
                <div class="vbar-bar is-peer" style="height:${hp}%" data-tip="${g.tipPeer}"></div>
              </div>
              <div class="vbar-col">
                <span class="vbar-val is-ours">${vo}</span>
                <div class="vbar-bar is-ours" style="height:${ho}%" data-tip="<strong>${g.tipOurs}</strong>">
                  <span class="vbar-delta">${g.delta}</span>
                </div>
              </div>
            </div>
          </div>`;
      })
      .join("");

    const labelsHtml = cfg.groups
      .map((g) => `<div class="vbar-lab">${g.label}<small>${g.sub}</small></div>`)
      .join("");

    pairedRoot.innerHTML = `<div class="vbar-grid">${hlines}${groupsHtml}</div><div class="vbar-labels">${labelsHtml}</div>`;
    bindTooltips(pairedRoot);
  }

  document.querySelectorAll("[data-paired-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-paired-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderPairedChart(btn.dataset.pairedTab);
    });
  });
  renderPairedChart("success");

  /* ==================== 6. INTERACTIVE FRONTIER LIBERO COMPARISON ==================== */
  const frontierRows = [
    { name: "Qwen3.8-27B Base", sub: "Same harness · Zero-shot", val: 17.75, cls: "is-base", tip: "Base Qwen3.8-27B under our identical harness: 71 / 400 (17.75%)" },
    { name: "GPT-6.1 Sol (medium)*", sub: "Closed frontier · PEAR blog ref", val: 48.10, cls: "is-med", tip: "GPT-6.1 Sol medium effort (zero-shot, cited from PEAR blog): 48.1% overall (Goal 22.8% · Object 69.2% · Spatial 58.2% · Long 42.2%)" },
    { name: "GPT-6 Astra (medium)*", sub: "Closed frontier · PEAR blog ref", val: 49.30, cls: "is-med", tip: "GPT-6 Astra medium effort (zero-shot, cited from PEAR blog): 49.3% overall (Goal 26.0% · Object 67.0% · Spatial 59.4% · Long 44.6%)" },
    { name: "MIT PEAR (27B RL)", sub: "Same harness · 30k–50k GPU-h RL", val: 65.25, cls: "is-peer", tip: "MIT PEAR under our identical harness: 261 / 400 (65.25%). PEAR blog reports 74.4% under its own xhigh protocol." },
    { name: "ETA0-preview-27B (Ours)", sub: "Open-Weight 27B SFT · Same harness", val: 71.75, cls: "is-ours", ours: true, tip: "<strong>ETA0-preview-27B (Ours)</strong>: 287 / 400 (71.75%) — beats PEAR same-harness by +6.50 pp and outperforms closed Sol/Astra medium by +22.5~23.7 pp!" },
    { name: "GPT-6.1 Sol (max)*", sub: "Closed frontier · PEAR blog ref", val: 76.20, cls: "is-max", tip: "GPT-6.1 Sol max effort (zero-shot, cited from PEAR blog): 76.2% overall (Goal 78.8% · Object 83.4% · Spatial 76.8% · Long 65.8%)" },
    { name: "GPT-6 Astra (max)*", sub: "Closed frontier · PEAR blog ref", val: 80.60, cls: "is-max", tip: "GPT-6 Astra max effort (zero-shot, cited from PEAR blog): 80.6% overall (Goal 82.6% · Object 82.2% · Spatial 80.2% · Long 77.4%)" },
    { name: "Qwen / Kimi (Same Harness)", sub: "Same-setting API evals in progress", val: null, cls: "is-tbd", tip: "Same-harness evaluations for latest Qwen & Kimi models are currently being scheduled and will update here upon completion." }
  ];

  const frontierRoot = document.getElementById("frontier-chart");
  if (frontierRoot) {
    frontierRoot.innerHTML = frontierRows
      .map((r) => {
        const w = r.val === null ? 100 : r.val;
        const txt = r.val === null ? "Pending" : `${r.val.toFixed(2)}%`;
        return `
          <div class="hbar-row ${r.ours ? "is-ours-row" : ""}">
            <div class="hbar-name">${r.name}<small>${r.sub}</small></div>
            <div class="hbar-track">
              <div class="hbar-fill ${r.cls}" style="width:${w}%" data-tip="${r.tip}"></div>
            </div>
            <div class="hbar-score">${txt}</div>
          </div>`;
      })
      .join("");
    bindTooltips(frontierRoot);
  }

  /* ==================== 7. ANIMATED REAL-ROBOT DOT-MATRIX ==================== */
  const dotTracks = document.querySelectorAll("[data-dots-total]");
  dotTracks.forEach((track) => {
    const hit = Number(track.dataset.dotsHit || 0);
    const total = Number(track.dataset.dotsTotal || 0);
    const tone = track.dataset.dotsTone || "ours";
    const frag = document.createDocumentFragment();
    for (let i = 0; i < total; i++) {
      const dot = document.createElement("span");
      dot.className = `dot-unit ${i < hit ? `is-hit is-${tone}` : ""}`;
      dot.style.transitionDelay = `${i * 55}ms`;
      dot.dataset.tip = i < hit
        ? `<strong>Trial ${i + 1}: Succeeded</strong> (Zero real-robot fine-tuning)`
        : `Trial ${i + 1}: Incomplete`;
      frag.appendChild(dot);
    }
    track.appendChild(frag);
    bindTooltips(track);
  });

  const dotMatrix = document.getElementById("robot-dot-matrix");
  function revealDots() {
    if (!dotMatrix) return;
    dotMatrix.querySelectorAll(".dot-unit").forEach((d) => d.classList.add("is-in"));
  }
  if (dotMatrix && "IntersectionObserver" in window) {
    const obsDots = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          revealDots();
          obsDots.disconnect();
        }
      },
      { threshold: 0.2 }
    );
    obsDots.observe(dotMatrix);
  } else {
    revealDots();
  }

  /* ==================== 8. INTERACTIVE 10×10 WAFFLE DATA MIXTURE ==================== */
  const mixData = [
    { pct: 30, label: "Real-Robot Trajectories", sub: "AgiBot dual/single-arm · 18.7K trajectories", color: "#0a5bf5" },
    { pct: 30, label: "Simulation Trajectories", sub: "8 sources incl. LIBERO, LIBERO-Pro, RLBench & VLABench", color: "#18a8fb" },
    { pct: 25, label: "3D Waypoints & Poses", sub: "abc_waypoint · 1.23M trajectories", color: "#e63946" },
    { pct: 10, label: "Multi-Step Task Planning", sub: "abc_planning · 1.31M multi-step plans", color: "#0d9488" },
    { pct: 5,  label: "2D Grounding & PointQA", sub: "BBox / Point / Trace / PointQA visual localization", color: "#64748b" }
  ];

  const waffleGrid = document.getElementById("waffle-grid");
  const mixItems = document.querySelectorAll(".mix-item");
  const dcVal = document.getElementById("dc-val");
  const dcLab = document.getElementById("dc-lab");
  const dcSub = document.getElementById("dc-sub");
  let waffleTiles = [];

  if (waffleGrid) {
    // Column-major order (10 cols × 10 rows) matching clean vertical blocks: 30 / 30 / 25 / 10 / 5
    const colCat = [];
    mixData.forEach((m, idx) => {
      for (let k = 0; k < m.pct; k++) colCat.push(idx);
    });
    const frag = document.createDocumentFragment();
    for (let row = 0; row < 10; row++) {
      for (let col = 0; col < 10; col++) {
        const orderIdx = col * 10 + row;
        const catIdx = colCat[orderIdx] ?? 4;
        const m = mixData[catIdx];
        const tile = document.createElement("div");
        tile.className = "waffle-tile";
        tile.dataset.mix = String(catIdx);
        tile.style.background = m.color;
        tile.style.transitionDelay = `${(col * 3 + row) * 14}ms`;
        tile.dataset.tip = `<strong>${m.pct}% · ${m.label}</strong><br>${m.sub}`;
        frag.appendChild(tile);
      }
    }
    waffleGrid.appendChild(frag);
    waffleTiles = [...waffleGrid.querySelectorAll(".waffle-tile")];
    bindTooltips(waffleGrid);

    const revealWaffle = () => {
      waffleTiles.forEach((t) => t.classList.add("is-in"));
      setTimeout(() => {
        waffleTiles.forEach((t) => (t.style.transitionDelay = "0ms"));
      }, 950);
    };
    if ("IntersectionObserver" in window) {
      const obsWaf = new IntersectionObserver(
        (entries) => {
          if (entries.some((e) => e.isIntersecting)) {
            revealWaffle();
            obsWaf.disconnect();
          }
        },
        { threshold: 0.2 }
      );
      obsWaf.observe(waffleGrid);
    } else {
      revealWaffle();
    }
  }

  function highlightMix(idx) {
    mixItems.forEach((it) => it.classList.toggle("is-active", Number(it.dataset.mix) === idx));
    waffleTiles.forEach((t) => {
      const match = Number(t.dataset.mix) === idx;
      t.classList.toggle("is-dim", idx !== -1 && !match);
      t.classList.toggle("is-pop", idx !== -1 && match);
    });
    if (idx === -1) {
      if (dcVal) dcVal.textContent = "100 Tiles";
      if (dcLab) dcLab.textContent = "11.37B Input Tokens · 0.86× Epoch";
      if (dcSub) dcSub.textContent = "Each square = 1% of SFT training tokens · Hover to inspect";
      return;
    }
    const m = mixData[idx];
    if (dcVal) dcVal.textContent = `${m.pct}% Token Share`;
    if (dcLab) dcLab.textContent = m.label;
    if (dcSub) dcSub.textContent = m.sub;
  }

  [...waffleTiles, ...mixItems].forEach((el) => {
    const i = Number(el.dataset.mix);
    el.addEventListener("mouseenter", () => highlightMix(i));
    el.addEventListener("click", () => highlightMix(i));
  });
  const mixSection = document.getElementById("data-mixture");
  if (mixSection) {
    mixSection.addEventListener("mouseleave", () => highlightMix(-1));
  }

  /* ==================== 8. INTERACTIVE 6-BENCHMARK GENERAL AUDIT ==================== */
  const genData = [
    { name: "SWE-bench Pro V2", sub: "642 multi-file SWE (Pass@1)", base: 91.43, ours: 90.81, delta: "-0.62%", keep: true },
    { name: "LiveCodeBench v6", sub: "1,055 competitive coding", base: 78.96, ours: 79.53, delta: "+0.57%", keep: true },
    { name: "RealWorldQA", sub: "765 real-world VQA", base: 81.70, ours: 74.64, delta: "-7.06%", keep: false },
    { name: "ERQA", sub: "400 embodied spatial QA", base: 63.25, ours: 53.75, delta: "-9.50%", keep: false },
    { name: "SWE-bench Multimodal", sub: "99 image-grounded JS repair", base: 24.24, ours: 18.18, delta: "-6.06%", keep: false },
    { name: "DeepSWE 1.1", sub: "113 multi-language SWE", base: 40.71, ours: 22.12, delta: "-18.59%", keep: false }
  ];

  const genChart = document.getElementById("general-chart");
  if (genChart) {
    genChart.innerHTML = genData
      .map((g) => `
        <div class="hbar-row ${g.keep ? "is-ours-row" : ""}">
          <div class="hbar-name">${g.name}<small>${g.sub}</small></div>
          <div style="display:flex;flex-direction:column;gap:5px;">
            <div class="hbar-track" style="height:13px;">
              <div class="hbar-fill is-base" style="width:${g.base}%" data-tip="Base Qwen3.8-27B on ${g.name}: ${g.base.toFixed(2)}%"></div>
            </div>
            <div class="hbar-track" style="height:15px;">
              <div class="hbar-fill ${g.keep ? "is-ours" : "is-med"}" style="width:${g.ours}%" data-tip="<strong>ETA0-preview-27B</strong> on ${g.name}: ${g.ours.toFixed(2)}% (${g.delta} vs. base)"></div>
            </div>
          </div>
          <div class="hbar-score">${g.ours.toFixed(2)}%<small style="display:block;font-size:11px;color:${g.keep ? "#0f766e" : "#64748b"}">${g.delta}</small></div>
        </div>`)
      .join("");
    bindTooltips(genChart);
  }

  bindTooltips(document);
});
