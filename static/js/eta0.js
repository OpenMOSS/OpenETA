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
        btn.textContent = "Copied";
        setTimeout(() => (btn.textContent = orig), 1500);
      } catch (_) {
        btn.textContent = "Select & Copy";
      }
    });
  });

  /* ==================== 2. SHARED TOOLTIP ==================== */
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
      el.addEventListener("pointerdown", (e) => {
        if (e.pointerType === "mouse") return;
        showTip(el, e);
      });
    });
  }
  function showTip(el, e) {
    tooltip.innerHTML = el.dataset.tip;
    tooltip.classList.add("is-show");
    moveTip(e);
  }

  function moveTip(e) {
    const pad = 12;
    let x = e.clientX + pad;
    let y = e.clientY + pad;
    const rect = tooltip.getBoundingClientRect();
    if (x + rect.width > window.innerWidth - 10) x = e.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = e.clientY - rect.height - pad;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }

  /* ==================== 3. DEMONSTRATION REEL ==================== */
  const REEL = [
    {
      k: "flower",
      title: "Deformable flower arranging: live sunflower into a narrow vase",
      desc: "Given one real-robot demonstration in context and no coordinate hints, the model completes a continuous 181\u00a0s rollout: grasp the flexible stem, rotate it 90\u00b0 upright, align depth across the side and front views, insert into the narrow dark-blue vase, release.",
      meta: "Real Franka \u00b7 12\u00d7 \u00b7 16 model calls \u00b7 10 physical motions"
    },
    {
      k: "math",
      title: "Visual arithmetic and robotic handwriting",
      desc: "Reads equations across an external view and a 180\u00b0-inverted wrist view, solves them without a calculator, and writes the answers upright \u2014 2+3=5, then 5\u00d76=30 \u2014 lifting the pen between digits.",
      meta: "Simulation \u00b7 7\u00d7 \u00b7 39.2 s and 58.2 s \u00b7 no external solver"
    },
    {
      k: "carrot",
      title: "Cluttered pick-and-place: carrot into a woven basket",
      desc: "Zero real-robot fine-tuning on a table full of distractors: the carrot is localised from external and wrist RGB-D views and placed in the basket in seven physical actions.",
      meta: "Real Franka \u00b7 4\u00d7 \u00b7 9/10 \u00b7 14 model calls \u00b7 153 s"
    },
    {
      k: "chips",
      title: "Unseen everyday object: chip canister into the basket",
      desc: "Zero-shot on a cylindrical canister that never appeared in training: the grasp pose is adjusted before lifting, then the canister is placed in the basket.",
      meta: "Real Franka \u00b7 5\u00d7 \u00b7 3/5 on unseen objects"
    },
    {
      k: "can",
      title: "Spatial disambiguation and upright release",
      desc: "Resolves \u201cthe narrow upright silver can next to the green medicine box\u201d, adapts the grasp orientation, and sets the can down upright on the plate.",
      meta: "Real Franka \u00b7 8\u00d7 \u00b7 relational grounding held out"
    },
    {
      k: "piper",
      title: "Dual-arm transfer: bone and purple sweet potato",
      desc: "The same weights and the same protocol, zero-shot on a Songling Piper dual-arm station: both arms approach together, the right arm plates the sweet potato and retracts, the left arm carries the bone over the plate.",
      meta: "Songling Piper \u00b7 5\u00d7 \u00b7 three synchronized cameras"
    }
  ];

  const reelVideo = document.getElementById("reel-video");
  const reelTabs = Array.from(document.querySelectorAll(".reel-tab"));
  const reelTitle = document.getElementById("reel-title");
  const reelDesc = document.getElementById("reel-desc");
  const reelMeta = document.getElementById("reel-meta");
  const stillMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let reelIndex = 0;
  let reelVisible = false;

  const src = (d) => `static/videos/eta0/reel/${d.k}.mp4`;
  const poster = (d) => `static/images/eta0/reel/${d.k}.jpg`;

  function rules() {
    return reelTabs.map((t) => t.querySelector(".reel-rule i"));
  }

  function paintProgress(ratio) {
    const pct = isFinite(ratio) ? `${Math.min(Math.max(ratio, 0), 1) * 100}%` : "0%";
    rules().forEach((bar, i) => {
      bar.style.width = i === reelIndex ? pct : "0%";
    });
  }

  function loadReel(i, autoplay) {
    reelIndex = (i + REEL.length) % REEL.length;
    const d = REEL[reelIndex];
    reelTabs.forEach((t, n) => {
      const on = n === reelIndex;
      t.classList.toggle("is-active", on);
      t.setAttribute("aria-selected", on ? "true" : "false");
    });
    reelTitle.textContent = d.title;
    reelDesc.textContent = d.desc;
    reelMeta.textContent = d.meta;
    reelVideo.poster = poster(d);
    reelVideo.src = src(d);
    reelVideo.load();
    paintProgress(0);
    if (autoplay && reelVisible && !stillMotion) {
      const p = reelVideo.play();
      if (p && p.catch) p.catch(() => {});
    }
  }

  if (reelVideo) {
    reelTabs.forEach((tab, i) => {
      tab.addEventListener("click", () => loadReel(i, true));
    });

    reelVideo.addEventListener("timeupdate", () => {
      const d = reelVideo.duration;
      if (d && isFinite(d)) paintProgress(reelVideo.currentTime / d);
    });
    reelVideo.addEventListener("ended", () => loadReel(reelIndex + 1, true));
    reelVideo.addEventListener("click", () => {
      if (reelVideo.paused) {
        const p = reelVideo.play();
        if (p && p.catch) p.catch(() => {});
      } else {
        reelVideo.pause();
      }
    });

    if (!stillMotion && "IntersectionObserver" in window) {
      const obs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            reelVisible = entry.isIntersecting;
            if (entry.isIntersecting) {
              const p = reelVideo.play();
              if (p && p.catch) p.catch(() => {});
            } else {
              reelVideo.pause();
            }
          });
        },
        { threshold: 0.5 }
      );
      obs.observe(reelVideo);
    }
    loadReel(0, false);
  }

  /* ==================== 4. INTERACTIVE ETA CLOSED-LOOP WORKFLOW ==================== */
  const wfSteps = [
    {
      pill: "Step 1 · Observe",
      title: "Multi-View Physical Perception & Proprioception",
      desc: "Each turn streams synchronized external and wrist RGB-D views together with current Cartesian pose and gripper state directly into context—removing bespoke vision pipelines.",
      code: `{
  "observation_id": "obs_007",
  "views": ["external_rgbd_512", "wrist_rgbd_512"],
  "tcp_pose_mm": [412.4, -38.1, 248.0],
  "gripper_state": "closed_holding_stem"
}`,
      iclNote: "Dual-System ICL active: 1 real-robot demonstration (keyframes + reference trajectory) is prepended in context without weight updates."
    },
    {
      pill: "Step 2 · Think",
      title: "Visual Grounding & Chain-of-Thought Spatial Planning",
      desc: "ETA0-27B reasons over 3D geometry, depth alignment, and contact constraints in Chain-of-Thought—separating true 3D rim alignment from misleading 2D image overlap before moving.",
      code: `<think>
External view shows the stem is now upright (90 deg rotated),
but front depth indicates the cut tip is still ~18 mm left of
the vase opening. Align directly above rim center before
descending vertically.
</think>`,
      iclNote: "Dual-System ICL active: 1-shot guidance anchors the 90-degree stem reorientation strategy, avoiding redundant turns."
    },
    {
      pill: "Step 3 · Act",
      title: "Minimalist Structured Primitives (cartesian-effectors)",
      desc: "Rather than task-specific scripts or skill libraries, the model emits one bounded JSON call from a 5-tool vocabulary shared identically across simulation, Franka, and Piper.",
      code: `{
  "tool": "move",
  "coordinate_frame": "franka_base",
  "position_mm": [468.0, 124.5, 196.0],
  "rotation_vector_deg": [178.2, 4.1, -86.5],
  "gripper": "hold"
}`,
      iclNote: "Same 5 primitives (mark_point, bbox, move, read_pose, finish)—no extra APIs or fine-tuning required."
    },
    {
      pill: "Step 4 · Verify",
      title: "Physical Execution, Trusted Receipt & Self-Correction",
      desc: "The low-level controller executes safely and returns a receipt plus fresh post-action views. If a grasp slips or misses alignment, the agent observes the error and recovers on the next turn.",
      code: `{
  "receipt": "motion_completed",
  "fresh_observation_required": true,
  "visual_check": "stem_inside_vase_and_self_supporting",
  "next_action": { "tool": "finish", "status": "success" }
}`,
      iclNote: "Closed-loop verification confirms the flower stays upright inside the vase after release before calling finish."
    }
  ];

  let wfIdx = 0;
  let wfPlaying = true;
  let wfIcl = false;
  let wfTimer = null;

  const wfNodes = document.querySelectorAll(".wf-node");
  const wfPaths = document.querySelectorAll(".wf-path");
  const wfTabs = document.querySelectorAll(".wf-tab");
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
    wfTabs.forEach((t) => {
      t.classList.toggle("is-active", Number(t.dataset.wfStep) === wfIdx);
    });
    if (wfIclPath) wfIclPath.classList.toggle("is-icl-on", wfIcl);
    if (wfIclNode) wfIclNode.style.opacity = wfIcl ? "1" : "0.3";
  }

  function startWfLoop() {
    clearInterval(wfTimer);
    if (!wfPlaying) return;
    wfTimer = setInterval(() => renderWorkflow(wfIdx + 1), 3600);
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
  wfTabs.forEach((t) => {
    t.addEventListener("click", () => {
      renderWorkflow(Number(t.dataset.wfStep));
      startWfLoop();
    });
  });
  if (wfPlayBtn) {
    wfPlayBtn.addEventListener("click", () => {
      wfPlaying = !wfPlaying;
      wfPlayBtn.textContent = wfPlaying ? "Pause" : "Auto-Play";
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
    const wfSection = document.getElementById("workflow");
    if (!stillMotion && wfSection && "IntersectionObserver" in window) {
      const wfObs = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) startWfLoop();
            else clearInterval(wfTimer);
          });
        },
        { threshold: 0.2 }
      );
      wfObs.observe(wfSection);
    } else {
      startWfLoop();
    }
  }

  /* ==================== 5. INTERACTIVE 1,640-TASK EVALUATION CHART ==================== */
  const pairedViews = {
    success: {
      mode: "vbar",
      subtitle: "Identical OpenETA-Harness · 1,640 aligned tasks (H200 BF16 TP2, 60-min budget, dynamic 262K context). Higher is better.",
      showLegend: true,
      max: 100,
      ticks: [0, 20, 40, 60, 80, 100],
      unit: "%",
      groups: [
        { label: "LIBERO", sub: "400 tasks", base: 18.25, ours: 83.25, delta: "+65.00 pp", tipBase: "Qwen3.8-27B Base: 73 / 400 (18.25%)", tipOurs: "ETA0-27B: 333 / 400 (83.25%) · +65.00 pp vs. Base" },
        { label: "LIBERO-Pro", sub: "1,000 tasks", base: 19.70, ours: 78.20, delta: "+58.50 pp", tipBase: "Qwen3.8-27B Base: 197 / 1,000 (19.70%)", tipOurs: "ETA0-27B: 782 / 1,000 (78.20%) · +58.50 pp vs. Base" },
        { label: "RoboCasa", sub: "240 tasks", base: 35.83, ours: 40.42, delta: "+4.59 pp", tipBase: "Qwen3.8-27B Base: 86 / 240 (35.83%)", tipOurs: "ETA0-27B: 97 / 240 (40.42%) · +4.59 pp vs. Base" },
        { label: "1,640 Total", sub: "Full suite", base: 21.71, ours: 73.90, delta: "+52.19 pp", tipBase: "Qwen3.8-27B Base: 356 / 1,640 (21.71%)", tipOurs: "ETA0-27B: 1,212 / 1,640 (73.90%) · +52.19 pp vs. Base (>3×)" }
      ]
    },
    libero_time: {
      mode: "hbar",
      subtitle: "LIBERO average runtime per succeeded task (minutes, lower is faster). ETA0-27B achieves 83.25% in 5.96 min — 10.6× faster than Kimi K3.1 Pro.",
      showLegend: false,
      max: 70,
      rows: [
        { name: "ETA0-27B (Ours)", sub: "83.25% · Same harness · 10.6× faster", val: 5.96, cls: "is-ours", ours: true, tip: "<strong>ETA0-27B (Ours)</strong>: 5.96 min avg per succeeded LIBERO task (83.25% success) — 10.6× faster than Kimi K3.1 Pro, 3.1× faster than Base" },
        { name: "PEAR (Official Report*)", sub: "74.40% · Official xhigh report", val: 6.61, cls: "is-max", tip: "PEAR official report reference: 6.61 min avg per succeeded LIBERO task (74.40% success)" },
        { name: "Qwen3.8-27B Base", sub: "18.25% · Same harness", val: 18.62, cls: "is-base", tip: "Qwen3.8-27B Base (same harness): 18.62 min avg per succeeded LIBERO task (18.25% success)" },
        { name: "Kimi K3.1 Pro", sub: "63.85% · Same harness", val: 63.30, cls: "is-peer", tip: "Kimi K3.1 Pro (same harness): 63.30 min avg per succeeded LIBERO task (63.85% success)" }
      ]
    }
  };

  /* Bars are drawn in, not popped: the figure arrives when it reaches the
     screen. Growth is a transform, so nothing in the layout moves. */
  function growChart(root) {
    if (!root) return;
    const bars = Array.from(root.querySelectorAll(".vbar-bar, .hbar-fill"));
    const run = () => {
      bars.forEach((b, i) => {
        if (stillMotion) b.classList.add("is-grown");
        else window.setTimeout(() => b.classList.add("is-grown"), 40 + i * 32);
      });
    };
    if (stillMotion || !("IntersectionObserver" in window)) {
      run();
      return;
    }
    let done = false;
    const fire = () => {
      if (done) return;
      done = true;
      run();
    };
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          fire();
          obs.disconnect();
        }
      },
      { threshold: 0.2 }
    );
    obs.observe(root);
    // Safety net for the observer never firing, but only while the figure is
    // actually on screen - otherwise the chart grows before anyone scrolls.
    window.setTimeout(() => {
      const r = root.getBoundingClientRect();
      if (r.top < window.innerHeight && r.bottom > 0) fire();
    }, 1200);
  }

  const pairedRoot = document.getElementById("paired-chart");
  const pairedSub = document.getElementById("paired-sub");
  const pairedLegend = document.getElementById("paired-legend");

  function renderPairedChart(key) {
    const cfg = pairedViews[key];
    if (!pairedRoot || !cfg) return;
    if (pairedSub) pairedSub.textContent = cfg.subtitle;
    if (pairedLegend) pairedLegend.style.display = cfg.showLegend ? "flex" : "none";

    if (cfg.mode === "hbar") {
      pairedRoot.innerHTML = `<div class="hbar-list">${cfg.rows
        .map((r) => {
          const w = Math.min(100, (r.val / cfg.max) * 100);
          return `
            <div class="hbar-row ${r.ours ? "is-ours-row" : ""}">
              <div class="hbar-name">${r.name}<small>${r.sub}</small></div>
              <div class="hbar-track">
                <div class="hbar-fill ${r.cls}" style="width:${w.toFixed(1)}%" data-tip="${r.tip}"></div>
              </div>
              <div class="hbar-score">${r.val.toFixed(2)}m</div>
            </div>`;
        })
        .join("")}</div>`;
      bindTooltips(pairedRoot);
      growChart(pairedRoot);
      return;
    }

    const hlines = cfg.ticks
      .map((t) => {
        const pct = (t / cfg.max) * 100;
        return `<div class="vbar-hline" style="bottom:${pct}%"><span>${t}${cfg.unit}</span></div>`;
      })
      .join("");

    const groupsHtml = cfg.groups
      .map((g) => {
        const hb = Math.min(100, (g.base / cfg.max) * 100);
        const ho = Math.min(100, (g.ours / cfg.max) * 100);
        const vb = `${g.base.toFixed(2)}${cfg.unit}`;
        const vo = `${g.ours.toFixed(2)}${cfg.unit}`;
        return `
          <div class="vbar-group">
            <div class="vbar-pair">
              <div class="vbar-col">
                <span class="vbar-val is-base">${vb}</span>
                <div class="vbar-bar is-base" style="height:${hb}%" data-tip="${g.tipBase}"></div>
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
    growChart(pairedRoot);
  }

  document.querySelectorAll("[data-paired-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-paired-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      renderPairedChart(btn.dataset.pairedTab);
    });
  });
  renderPairedChart("success");

  /* ==================== 6. FRONTIER LIBERO REFERENCE ==================== */
  const frontierRows = [
    { name: "Qwen3.8-27B Base", sub: "Same harness · Zero-shot · 18.62 min", val: 18.25, cls: "is-base", tip: "Base Qwen3.8-27B under OpenETA-Harness: 73 / 400 (18.25%, 18.62 min avg)" },
    { name: "GPT-6.1 Sol (medium)*", sub: "Closed frontier · Public report", val: 48.10, cls: "is-med", tip: "GPT-6.1 Sol medium effort (public report): 48.10% overall" },
    { name: "GPT-6 Astra (medium)*", sub: "Closed frontier · Public report", val: 49.30, cls: "is-med", tip: "GPT-6 Astra medium effort (public report): 49.30% overall" },
    { name: "Kimi K3.1 Pro", sub: "Open frontier · Same harness · 63.3 min", val: 63.85, cls: "is-peer", tip: "Kimi K3.1 Pro under OpenETA-Harness: 63.85% success, 63.3 min avg per succeeded task" },
    { name: "PEAR (Same Harness)", sub: "27B Pure RL · OpenETA-Harness", val: 65.25, cls: "is-peer", tip: "PEAR under OpenETA-Harness: 261 / 400 (65.25%)" },
    { name: "PEAR (Public Report)*", sub: "27B Pure RL · Official xhigh · 6.61 min", val: 74.40, cls: "is-max", tip: "PEAR under its official xhigh evaluation report: 74.40% (6.61 min avg)" },
    { name: "GPT-6.1 Sol (max)*", sub: "Closed frontier · Public report", val: 76.20, cls: "is-max", tip: "GPT-6.1 Sol max effort (public report): 76.20% overall" },
    { name: "GPT-6 Astra (max)*", sub: "Closed frontier · Public report", val: 80.60, cls: "is-max", tip: "GPT-6 Astra max effort (public report): 80.60% overall" },
    { name: "ETA0-27B (Ours)", sub: "Open 27B · Same harness · 5.96 min", val: 83.25, cls: "is-ours", ours: true, tip: "<strong>ETA0-27B (Ours)</strong>: 333 / 400 (83.25%, 5.96 min/task) — surpasses GPT-6 Astra max (80.60%) and +65.00 pp over Base" }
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
    growChart(frontierRoot);
  }

  /* ==================== 7. REAL-ROBOT DOT-MATRIX ==================== */
  const dotTracks = document.querySelectorAll("[data-dots-total]");
  dotTracks.forEach((track) => {
    const hit = Number(track.dataset.dotsHit || 0);
    const total = Number(track.dataset.dotsTotal || 0);
    const tone = track.dataset.dotsTone || "ours";
    const frag = document.createDocumentFragment();
    for (let i = 0; i < total; i++) {
      const dot = document.createElement("span");
      dot.className = `dot-unit ${i < hit ? `is-hit is-${tone}` : ""}`;
      dot.style.transitionDelay = `${i * 25}ms`;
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
    { pct: 30, label: "Real-Robot Trajectories", sub: "AgiBot dual/single-arm · 18.7K trajectories", color: "#3b8047" },
    { pct: 30, label: "Simulation Trajectories", sub: "8 sources incl. LIBERO, LIBERO-Pro, RLBench, VLABench & strong-model rollouts", color: "#93bf65" },
    { pct: 25, label: "3D Waypoints & Poses", sub: "Waypoint data · ~1.26M trajectories", color: "#1565d8" },
    { pct: 10, label: "Multi-Step Task Planning", sub: "Planning data · ~1.34M multi-step plans", color: "#5b9cf0" },
    { pct: 5,  label: "2D Grounding & PointQA", sub: "BBox / Point / Trace / PointQA localization", color: "#a3a399" }
  ];

  const waffleGrid = document.getElementById("waffle-grid");
  const mixItems = document.querySelectorAll(".mix-item");
  const dcVal = document.getElementById("dc-val");
  const dcLab = document.getElementById("dc-lab");
  const dcSub = document.getElementById("dc-sub");
  let waffleTiles = [];

  if (waffleGrid) {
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
        tile.style.transitionDelay = `${(col * 2 + row) * 6}ms`;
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
      }, 850);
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
    });
    if (idx === -1) {
      if (dcVal) dcVal.textContent = "100 Tiles";
      if (dcLab) dcLab.textContent = "1 tile = 1% Stage-1 tokens";
      if (dcSub) dcSub.textContent = "Hover or click any category to inspect";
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

  /* ==================== 9. 6-BENCHMARK GENERAL CAPABILITY AUDIT ==================== */
  const genData = [
    { name: "SWE-bench Pro V2", sub: "642 multi-file SWE (Pass@1)", base: 91.43, ours: 90.81, delta: "-0.62%", keep: true, tone: "is-ours" },
    { name: "LiveCodeBench v6", sub: "1,055 competitive coding", base: 78.96, ours: 79.53, delta: "+0.57%", keep: true, tone: "is-ours-light" },
    { name: "RealWorldQA", sub: "765 real-world VQA", base: 81.70, ours: 74.64, delta: "-7.06%", keep: false, tone: "is-med" },
    { name: "ERQA", sub: "400 embodied spatial QA", base: 63.25, ours: 53.75, delta: "-9.50%", keep: false, tone: "is-med" },
    { name: "SWE-bench Multimodal", sub: "99 image-grounded JS repair", base: 24.24, ours: 18.18, delta: "-6.06%", keep: false, tone: "is-med" },
    { name: "DeepSWE 1.1", sub: "113 multi-language SWE", base: 40.71, ours: 22.12, delta: "-18.59%", keep: false, tone: "is-med" }
  ];

  const genChart = document.getElementById("general-chart");
  if (genChart) {
    genChart.innerHTML = genData
      .map((g) => `
        <div class="hbar-row ${g.keep ? "is-ours-row" : ""}">
          <div class="hbar-name">${g.name}<small>${g.sub}</small></div>
          <div style="display:flex;flex-direction:column;gap:4px;">
            <div class="hbar-track" style="height:12px;">
              <div class="hbar-fill is-base" style="width:${g.base}%" data-tip="Base Qwen3.8-27B on ${g.name}: ${g.base.toFixed(2)}%"></div>
            </div>
            <div class="hbar-track" style="height:14px;">
              <div class="hbar-fill ${g.tone}" style="width:${g.ours}%" data-tip="<strong>ETA0-27B</strong> on ${g.name}: ${g.ours.toFixed(2)}% (${g.delta} vs. base)"></div>
            </div>
          </div>
          <div class="hbar-score">${g.ours.toFixed(2)}%<small style="display:block;font-size:11px;color:${g.keep ? "#2a5f34" : "#6b6b62"}">${g.delta}</small></div>
        </div>`)
      .join("");
    bindTooltips(genChart);
    growChart(genChart);
  }


  /* ==================== 8. CONTENTS RAIL ==================== */
  const tocNav = document.getElementById("toc");
  const heroBand = document.querySelector(".hero-band");
  const tocSections = Array.from(document.querySelectorAll("main section[id]")).filter(
    (s) => s.querySelector(".sec-title")
  );

  if (tocNav && tocSections.length) {
    const buildList = () => {
      const ol = document.createElement("ol");
      tocSections.forEach((section, i) => {
        const li = document.createElement("li");
        const a = document.createElement("a");
        a.href = `#${section.id}`;
        const num = document.createElement("span");
        num.className = "toc-n";
        num.textContent = String(i + 1);
        a.appendChild(num);
        a.appendChild(document.createTextNode(section.querySelector(".sec-title").textContent.trim()));
        li.appendChild(a);
        ol.appendChild(li);
      });
      return ol;
    };

    tocNav.querySelector(".toc-slot").appendChild(buildList());
    tocNav.hidden = false;
    tocNav.dataset.ready = "1";

    let mobileToc = null;
    if (heroBand) {
      mobileToc = document.createElement("details");
      mobileToc.className = "toc-m";
      const summary = document.createElement("summary");
      summary.textContent = "Contents";
      mobileToc.appendChild(summary);
      mobileToc.appendChild(buildList());
      mobileToc.addEventListener("click", (e) => {
        if (e.target.closest("a")) mobileToc.open = false;
      });
      heroBand.after(mobileToc);
    }

    const tocLinks = Array.from(tocNav.querySelectorAll("a"));
    const syncRailVisibility = () => {};
    let spyQueued = false;
    const updateSpy = () => {
      const line = window.innerHeight * 0.3;
      let current = -1;
      tocSections.forEach((section, i) => {
        if (section.getBoundingClientRect().top <= line) current = i;
      });
      tocLinks.forEach((a, i) => {
        if (i === current) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
      syncRailVisibility();
    };
    window.addEventListener(
      "scroll",
      () => {
        if (spyQueued) return;
        spyQueued = true;
        requestAnimationFrame(() => {
          spyQueued = false;
          updateSpy();
        });
      },
      { passive: true }
    );
    updateSpy();
    syncRailVisibility();
  }

  bindTooltips(document);
});
