/**
 * Interactive Companion Site Logic for IEEE T-ICPS Networked Humanoid ICPS
 * Zero external JS dependencies; strict modern-web-guidance compliance.
 */

const COLORS = {
  hold: "#b82e2e",
  rta_tau1: "#1d6fa5",
  rta_tau0: "#0c806a",
  split_upper: "#5b4b9e",
  a3: "#165682",
  g1: "#c25313",
  arm: "#5a6b7c",
  grid: "#e5ecf4",
  gridStrong: "#cbd6e2",
  axis: "#5b748e",
  ink: "#0c2238",
  plotBg: "#fafcff",
  ssShade: "rgba(22, 86, 130, 0.10)",
};

const REC_LABELS = {
  hold: "Pure Edge Hold",
  rta_tau2: "RTA \u03c4 \u2264 2 (40 ms)",
  rta_tau1: "RTA \u03c4 \u2264 1 (20 ms)",
  rta_tau0: "RTA \u03c4 = 0 (Strict)",
  split_upper: "Split Upper (15+14)",
};

const PROF_LABELS = {
  spaced_5pct: "Spaced 5%",
  burst_5pct: "Burst 5%",
  tsn_jitter: "TSN Jitter",
  urllc_mixed: "5G URLLC Mixed",
  ge_wireless: "Gilbert-Elliott",
};

const PROF_INSIGHTS = {
  spaced_5pct: "At 4.97% packet loss, Hold reached the horizon on 14/16 A3 and 16/16 G1 runs. Drops are spaced within blocks; some adjacent blocks produce a two-tick gap.",
  burst_5pct: "At the same 4.97% loss, blockwise bursts gave 9/16 completions on A3 Hold and 15/16 on G1 Hold. Adjacent blocks produced an eight-drop run in seed 7.",
  tsn_jitter: "One-tick release jitter never exceeds the one- or two-tick fallback thresholds. A3 Hold completed 10/16; zero-threshold fallback completed 16/16 with a median 15.12% local calls.",
  urllc_mixed: "Under synthetic mixed losses and delays, Hold completed 0/16 runs per platform. Split completed 10/16 on A3 and 16/16 on G1.",
  ge_wireless: "In the fading profile, G1 completed 16/16 at a two-tick threshold and 2.45% median local calls. A3 completed 16/16 at a zero threshold and 6.01% median local calls.",
};

let DATA = null;

/* ==========================================================================
   HiDPI Canvas Helpers
   ========================================================================== */
function prepCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Number(canvas.dataset.cssWidth || canvas.getAttribute("width") || canvas.clientWidth);
  const h = Number(canvas.dataset.cssHeight || canvas.getAttribute("height") || canvas.clientHeight);
  canvas.dataset.cssWidth = String(w);
  canvas.dataset.cssHeight = String(h);
  const targetW = Math.round(w * dpr);
  const targetH = Math.round(h * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function drawTopRoundedBar(ctx, x, y, w, h, r) {
  if (h <= 0) return;
  const rad = Math.min(r, w / 2, h);
  ctx.beginPath();
  ctx.moveTo(x, y + h);
  ctx.lineTo(x, y + rad);
  ctx.arcTo(x, y, x + rad, y, rad);
  ctx.arcTo(x + w, y, x + w, y + rad, rad);
  ctx.lineTo(x + w, y + h);
  ctx.closePath();
  ctx.fill();
}

/* ==========================================================================
   0. Header Scroll Shadow, Mobile Drawer & Active Section Scroll-Spy
   ========================================================================== */
function initHeaderAndNav() {
  const header = document.getElementById("site-header");
  const toggle = document.getElementById("nav-toggle");
  const mobileNav = document.getElementById("mobile-nav");

  const onScroll = () => {
    header.classList.toggle("is-scrolled", window.scrollY > 12);
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  if (toggle && mobileNav) {
    const closeMenu = () => {
      toggle.setAttribute("aria-expanded", "false");
      mobileNav.hidden = true;
    };
    toggle.addEventListener("click", () => {
      const open = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!open));
      mobileNav.hidden = open;
    });
    mobileNav.querySelectorAll("a").forEach((a) => {
      a.addEventListener("click", closeMenu);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !mobileNav.hidden) {
        closeMenu();
        toggle.focus();
      }
    });
  }

  // Active section scroll-spy
  const sections = Array.from(document.querySelectorAll("main > section[id]")).filter((s) => s.id !== "top");
  const navLinks = Array.from(document.querySelectorAll(".nav-links a[href^='#'], .mobile-nav-links a[href^='#']"));
  if ("IntersectionObserver" in window && sections.length) {
    const setActive = (id) => {
      navLinks.forEach((link) => {
        if (link.getAttribute("href") === `#${id}`) {
          link.setAttribute("aria-current", "location");
        } else {
          link.removeAttribute("aria-current");
        }
      });
    };
    const observer = new IntersectionObserver(
      (entries) => {
        if (window.scrollY < 160) {
          navLinks.forEach((link) => link.removeAttribute("aria-current"));
          return;
        }
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length) setActive(visible[0].target.id);
      },
      { rootMargin: "-18% 0px -65% 0px", threshold: [0, 0.25, 0.5] }
    );
    sections.forEach((sec) => observer.observe(sec));
    window.addEventListener("scroll", () => {
      if (window.scrollY < 160) {
        navLinks.forEach((link) => link.removeAttribute("aria-current"));
      } else if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 40) {
        setActive("reproducibility");
      }
    }, { passive: true });
  }
}

/* ==========================================================================
   1. Synchronized Dual-Platform Video Controls
   ========================================================================== */
function initVideos() {
  const vidA3 = document.getElementById("vid-a3");
  const vidG1 = document.getElementById("vid-g1");
  const toolbar = document.querySelector(".video-toolbar");
  const btnPlay = document.getElementById("btn-sync-play");
  const btnPause = document.getElementById("btn-sync-pause");
  const btnReset = document.getElementById("btn-sync-reset");
  const speedSel = document.getElementById("sync-speed");
  const timeEl = document.getElementById("sync-time");
  const syncBar = document.getElementById("video-sync-bar");
  const progressFill = document.getElementById("sync-progress-fill");
  const jumpBtns = document.querySelectorAll(".phase-chip[data-jump]");

  const fmtTime = (sec) => {
    const s = Math.max(0, sec || 0);
    const m = Math.floor(s / 60);
    const r = (s - m * 60).toFixed(1).padStart(4, "0");
    return `${String(m).padStart(2, "0")}:${r}`;
  };

  const getDur = () => (vidA3.duration && isFinite(vidA3.duration) ? vidA3.duration : 148.2);

  const updatePlayState = () => {
    const playing = !vidA3.paused && !vidA3.ended;
    toolbar?.classList.toggle("is-playing", playing);
  };

  const updateReadout = () => {
    const cur = vidA3.currentTime || 0;
    const dur = getDur();
    timeEl.textContent = `${fmtTime(cur)} / ${fmtTime(dur)}`;
    if (progressFill) {
      progressFill.style.inlineSize = `${Math.min(100, Math.max(0, (cur / dur) * 100)).toFixed(2)}%`;
    }
    if (syncBar) {
      syncBar.setAttribute("aria-valuemax", dur.toFixed(1));
      syncBar.setAttribute("aria-valuenow", cur.toFixed(1));
      syncBar.setAttribute("aria-valuetext", `${fmtTime(cur)} of ${fmtTime(dur)}`);
    }
  };

  const seekBoth = (targetSec) => {
    const dur = getDur();
    const t = Math.max(0, Math.min(dur, targetSec));
    vidA3.currentTime = t;
    vidG1.currentTime = t;
    updateReadout();
  };

  vidA3.addEventListener("timeupdate", updateReadout);
  vidA3.addEventListener("play", updatePlayState);
  vidA3.addEventListener("pause", updatePlayState);
  vidA3.addEventListener("ended", updatePlayState);

  if (syncBar) {
    const seekFromPointer = (e) => {
      const rect = syncBar.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      jumpBtns.forEach((b) => b.setAttribute("aria-pressed", "false"));
      seekBoth(frac * getDur());
    };
    syncBar.addEventListener("pointerdown", seekFromPointer);
    syncBar.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight") {
        e.preventDefault();
        seekBoth((vidA3.currentTime || 0) + 5);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        seekBoth((vidA3.currentTime || 0) - 5);
      } else if (e.key === "Home") {
        e.preventDefault();
        seekBoth(0);
      } else if (e.key === "End") {
        e.preventDefault();
        seekBoth(getDur());
      }
    });
  }

  btnPlay.addEventListener("click", () => {
    const t = vidA3.currentTime;
    if (Math.abs(vidG1.currentTime - t) > 0.15) vidG1.currentTime = t;
    vidA3.play().catch(() => {});
    vidG1.play().catch(() => {});
  });

  btnPause.addEventListener("click", () => {
    vidA3.pause();
    vidG1.pause();
  });

  btnReset.addEventListener("click", () => {
    seekBoth(0);
    jumpBtns.forEach((b) => b.setAttribute("aria-pressed", "false"));
  });

  speedSel.addEventListener("change", () => {
    const rate = Number(speedSel.value) || 1;
    vidA3.playbackRate = rate;
    vidG1.playbackRate = rate;
  });

  jumpBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = Number(btn.dataset.jump);
      seekBoth(target);
      jumpBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      vidA3.play().catch(() => {});
      vidG1.play().catch(() => {});
    });
  });
}

/* ==========================================================================
   2. Native <dialog closedby="any"> Lightbox + Gallery Navigation + Fallback
   ========================================================================== */
function initLightbox() {
  const dialog = document.getElementById("fig-lightbox");
  const titleEl = document.getElementById("lightbox-title");
  const counterEl = document.getElementById("lightbox-counter");
  const imgEl = document.getElementById("lightbox-img");
  const capEl = document.getElementById("lightbox-cap");
  const rawEl = document.getElementById("lightbox-raw");
  const btnPrev = document.getElementById("lightbox-prev");
  const btnNext = document.getElementById("lightbox-next");

  // Build ordered gallery items from #figures section
  const galleryTriggers = Array.from(document.querySelectorAll("#figures .fig-trigger"));
  const galleryItems = galleryTriggers.map((btn) => ({
    src: btn.dataset.figSrc || "",
    title: btn.dataset.figTitle || "Figure Preview",
    cap: btn.dataset.figCap || "",
    alt: btn.querySelector("img")?.alt || "",
  }));

  let activeIdx = 0;

  const showItem = (idx) => {
    if (!galleryItems.length) return;
    activeIdx = ((idx % galleryItems.length) + galleryItems.length) % galleryItems.length;
    const item = galleryItems[activeIdx];
    titleEl.textContent = item.title;
    counterEl.textContent = `${activeIdx + 1} / ${galleryItems.length}`;
    imgEl.src = item.src;
    imgEl.alt = item.alt;
    capEl.textContent = item.cap;
    if (rawEl) rawEl.href = item.src;
  };

  document.querySelectorAll(".fig-trigger").forEach((btn) => {
    btn.addEventListener("click", () => {
      const idx = Number(btn.dataset.figIndex);
      if (Number.isInteger(idx) && idx >= 0 && idx < galleryItems.length) {
        showItem(idx);
      } else {
        titleEl.textContent = btn.dataset.figTitle || "Figure Preview";
        counterEl.textContent = "Preview";
        imgEl.src = btn.dataset.figSrc || "";
        imgEl.alt = btn.querySelector("img")?.alt || "";
        capEl.textContent = btn.dataset.figCap || "";
        if (rawEl) rawEl.href = btn.dataset.figSrc || "#";
      }
      dialog.showModal();
    });
  });

  btnPrev?.addEventListener("click", () => showItem(activeIdx - 1));
  btnNext?.addEventListener("click", () => showItem(activeIdx + 1));

  dialog.addEventListener("keydown", (e) => {
    if (!dialog.open) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      showItem(activeIdx - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      showItem(activeIdx + 1);
    }
  });

  dialog.addEventListener("close", () => {
    dialog.returnValue = "";
  });

  // Fallback for browsers lacking native closedby="any"
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e, dlg) => {
      const r = dlg.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => {
      pressedOutside = outside(e, dialog);
    });
    dialog.addEventListener("pointerup", (e) => {
      if (pressedOutside && outside(e, dialog)) dialog.close();
    });
  }
}

/* ==========================================================================
   3. Accessible Single-Row Lab Tabs (Keyboard + hidden="until-found" Sync)
   ========================================================================== */
function initTabs(onTabActivate) {
  const tabs = Array.from(document.querySelectorAll(".lab-tab[role='tab']"));
  const panels = Array.from(document.querySelectorAll(".lab-panel[role='tabpanel']"));

  const activateTab = (tab, { moveFocus = false } = {}) => {
    const targetId = tab.dataset.panel;
    tabs.forEach((t) => {
      const isSelected = t === tab;
      t.setAttribute("aria-selected", String(isSelected));
      t.tabIndex = isSelected ? 0 : -1;
    });
    panels.forEach((p) => {
      if (p.id === targetId) {
        p.removeAttribute("hidden");
      } else {
        p.setAttribute("hidden", "until-found");
      }
    });
    tab.scrollIntoView({ block: "nearest", inline: "nearest" });
    if (moveFocus) tab.focus();
    onTabActivate(targetId);
  };

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = null;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx !== null) {
        e.preventDefault();
        activateTab(tabs[nextIdx], { moveFocus: true });
      }
    });
  });

  // Sync find-in-page beforematch event when browser reveals a hidden="until-found" panel
  panels.forEach((panel) => {
    panel.addEventListener("beforematch", () => {
      const tab = tabs.find((t) => t.dataset.panel === panel.id);
      if (tab) activateTab(tab);
    });
  });
}

/* ==========================================================================
   TAB 1: 50 Hz Collapse vs. Recovery Waveform Inspector
   ========================================================================== */
const waveState = {
  scenario: "a3_ge",
  visible: { hold: true, rta_tau1: true, rta_tau0: true, split_upper: true },
  idx: 499,
};

function renderWave() {
  if (!DATA) return;
  const sc = DATA.showcase[waveState.scenario];
  const N = sc.t.length;
  waveState.idx = Math.max(0, Math.min(N - 1, waveState.idx));

  const scrubber = document.getElementById("wave-scrubber");
  scrubber.max = String(N - 1);
  scrubber.value = String(waveState.idx);

  // Update telemetry readout bar
  const tCur = sc.t[waveState.idx];
  const inSS = sc.ss_spans.some(([a, b]) => tCur >= a && tCur < b);
  document.getElementById("rd-time").textContent = `${tCur.toFixed(2)} s`;
  const supEl = document.getElementById("rd-support");
  supEl.textContent = inSS ? "Single-Support" : "Double-Support";
  supEl.style.color = inSS ? COLORS.a3 : COLORS.ink;
  document.getElementById("rd-age").textContent = `${sc.age_ms[waveState.idx].toFixed(0)} ms${sc.rta1_calls[waveState.idx] ? " (RTA)" : ""}`;

  const fmtRec = (key) => {
    const tr = sc.traces[key];
    if (waveState.idx >= tr.dz_mm.length) return `Threshold @ ${tr.fall_t.toFixed(2)}s`;
    return `${tr.dz_mm[waveState.idx].toFixed(0)} mm / ${tr.power_w[waveState.idx].toFixed(0)} W`;
  };
  const hEl = document.getElementById("rd-hold");
  hEl.textContent = fmtRec("hold");
  hEl.style.color = waveState.idx >= sc.traces.hold.dz_mm.length ? COLORS.hold : COLORS.ink;
  document.getElementById("rd-rta1").textContent = fmtRec("rta_tau1");
  document.getElementById("rd-split").textContent = fmtRec("split_upper");

  // Draw 3 stacked subplots on HiDPI canvas
  const canvas = document.getElementById("canvas-wave");
  const { ctx, w, h } = prepCanvas(canvas);
  const padL = 66, padR = 20, padT = 36, padB = 34;
  const plotW = w - padL - padR;

  const peakPower = Math.max(...Object.values(sc.traces).map((tr) => Math.max(...tr.power_w)));
  const gridPower = Math.ceil(peakPower / 2000) * 500;
  const bands = [
    { y0: padT, bh: 96, label: "Age Ak (ms)", yMax: 150, ticks: [0, 50, 100, 150] },
    { y0: padT + 118, bh: 148, label: "Torso |\u0394z| (mm)", yMax: 275, ticks: [0, 100, 200, 250] },
    { y0: padT + 288, bh: 136, label: "Power P+ (W)", yMax: 4 * gridPower, ticks: [0, gridPower, 2 * gridPower, 3 * gridPower, 4 * gridPower] },
  ];

  // Top legend header cleanly above Band 0 (zero overlap with crosshair or spikes)
  {
    const ly = 14;
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    let lx = padL;

    ctx.fillStyle = "rgba(22, 86, 130, 0.18)";
    ctx.strokeStyle = "rgba(22, 86, 130, 0.42)";
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, lx, ly - 5, 13, 10, 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = COLORS.ink;
    ctx.fillText("Planned single support", lx + 18, ly);
    lx += 150;

    ctx.fillStyle = COLORS.rta_tau1;
    ctx.beginPath();
    ctx.moveTo(lx + 4, ly + 4);
    ctx.lineTo(lx, ly - 3);
    ctx.lineTo(lx + 8, ly - 3);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = COLORS.ink;
    ctx.fillText("RTA \u03c4\u22641 local trigger", lx + 14, ly);
    lx += 138;

    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(lx, ly);
    ctx.lineTo(lx + 18, ly);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = COLORS.ink;
    ctx.fillText("20 ms (1 tick) age bound", lx + 24, ly);
  }

  const tMin = sc.t[0] - 0.02, tMax = sc.t[N - 1];
  const xOf = (t) => padL + ((t - tMin) / (tMax - tMin)) * plotW;

  // Subtle tinted plot backgrounds
  bands.forEach((b) => {
    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(padL, b.y0, plotW, b.bh);
  });

  // Draw single-support shaded spans across bands 1 & 2
  ctx.fillStyle = COLORS.ssShade;
  sc.ss_spans.forEach(([a, b]) => {
    const x1 = xOf(a), x2 = xOf(b);
    ctx.fillRect(x1, bands[1].y0, x2 - x1, bands[1].bh);
    ctx.fillRect(x1, bands[2].y0, x2 - x1, bands[2].bh);
  });

  // Axes & horizontal grids
  bands.forEach((b, bi) => {
    b.ticks.forEach((tv) => {
      const y = b.y0 + b.bh - (tv / b.yMax) * b.bh;
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();

      ctx.fillStyle = COLORS.axis;
      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(String(tv), padL - 8, y);
    });

    // Y axis title
    ctx.save();
    ctx.translate(15, b.y0 + b.bh / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = COLORS.ink;
    ctx.textAlign = "center";
    ctx.font = "700 11px Inter, sans-serif";
    ctx.fillText(b.label, 0, 0);
    ctx.restore();

    // Box border
    ctx.strokeStyle = COLORS.gridStrong;
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, b.y0, plotW, b.bh);

    // X ticks on bottom band
    if (bi === 2) {
      const step = 2;
      const firstTick = Math.ceil(tMin / step) * step;
      ctx.fillStyle = COLORS.axis;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.font = "600 10.5px 'JetBrains Mono', monospace";
      for (let tt = firstTick; tt <= tMax; tt += step) {
        const xx = xOf(tt);
        ctx.strokeStyle = COLORS.gridStrong;
        ctx.beginPath();
        ctx.moveTo(xx, b.y0 + b.bh);
        ctx.lineTo(xx, b.y0 + b.bh + 4);
        ctx.stroke();
        ctx.fillText(`${tt} s`, xx, b.y0 + b.bh + 7);
      }
    }
  });

  // Band 0: Command age + tau=20ms dashed line + RTA triangles
  {
    const b = bands[0];
    const yOf = (v) => b.y0 + b.bh - (Math.min(v, b.yMax) / b.yMax) * b.bh;

    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#0284c7";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, yOf(20));
    ctx.lineTo(w - padR, yOf(20));
    ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.fillStyle = "rgba(194, 83, 19, 0.12)";
    ctx.beginPath();
    ctx.moveTo(xOf(sc.t[0] - 0.02), b.y0 + b.bh);
    for (let i = 0; i < N; i++) {
      ctx.lineTo(xOf(sc.t[i] - 0.02), yOf(sc.age_ms[i]));
    }
    ctx.lineTo(xOf(sc.t[N - 1] - 0.02), b.y0 + b.bh);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    ctx.strokeStyle = "#c25313";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const x = xOf(sc.t[i] - 0.02), y = yOf(sc.age_ms[i]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = "#1d6fa5";
    for (let i = 0; i < N; i++) {
      if (sc.rta1_calls[i]) {
        const x = xOf(sc.t[i] - 0.02), y = b.y0 + 8;
        ctx.beginPath();
        ctx.moveTo(x, y + 6.5);
        ctx.lineTo(x - 3.6, y);
        ctx.lineTo(x + 3.6, y);
        ctx.closePath();
        ctx.fill();
      }
    }
  }

  // Band 1: Torso |dz| + 250mm threshold
  {
    const b = bands[1];
    const yOf = (v) => b.y0 + b.bh - (Math.min(v, b.yMax) / b.yMax) * b.bh;

    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = COLORS.hold;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.moveTo(padL, yOf(250));
    ctx.lineTo(w - padR, yOf(250));
    ctx.stroke();
    ctx.restore();

    const order = ["rta_tau0", "split_upper", "rta_tau1", "hold"];
    order.forEach((key) => {
      if (!waveState.visible[key]) return;
      const arr = sc.traces[key].dz_mm;
      ctx.strokeStyle = COLORS[key];
      ctx.lineWidth = key === "hold" ? 2.25 : 1.75;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = xOf(sc.t[i]), y = yOf(arr[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });

    if (sc.traces.hold.fall_t && waveState.visible.hold) {
      const fx = xOf(sc.traces.hold.fall_t);
      ctx.save();
      ctx.setLineDash([3, 3]);
      ctx.strokeStyle = COLORS.hold;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(fx, b.y0);
      ctx.lineTo(fx, b.y0 + b.bh);
      ctx.stroke();
      ctx.restore();

      const lbl = `Hold threshold @ ${sc.traces.hold.fall_t.toFixed(2)} s`;
      ctx.font = "700 10.5px Inter, sans-serif";
      const lw = ctx.measureText(lbl).width + 14;
      const placeRight = fx + lw + 12 < w - padR;
      const bx = placeRight ? fx + 6 : fx - lw - 6;
      const by = b.y0 + 18;
      ctx.fillStyle = "rgba(254, 242, 242, 0.94)";
      ctx.strokeStyle = "rgba(184, 46, 46, 0.35)";
      ctx.lineWidth = 1;
      drawRoundedRect(ctx, bx, by, lw, 20, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#9f2020";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(lbl, bx + 7, by + 10);
    }
  }

  // Band 2: Positive Mechanical Power
  {
    const b = bands[2];
    const yOf = (v) => b.y0 + b.bh - (Math.min(v, b.yMax) / b.yMax) * b.bh;
    const order = ["rta_tau0", "split_upper", "rta_tau1", "hold"];
    order.forEach((key) => {
      if (!waveState.visible[key]) return;
      const arr = sc.traces[key].power_w;
      ctx.strokeStyle = COLORS[key];
      ctx.lineWidth = key === "hold" ? 2.1 : 1.55;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = xOf(sc.t[i]), y = yOf(arr[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
  }

  // Interactive vertical crosshair + timestamp pill + live value dots
  const cx = xOf(tCur);
  ctx.save();
  ctx.strokeStyle = "rgba(12, 34, 56, 0.62)";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.moveTo(cx, bands[0].y0);
  ctx.lineTo(cx, bands[2].y0 + bands[2].bh);
  ctx.stroke();

  // Floating timestamp pill cleanly above Band 0
  const pillTxt = `t = ${tCur.toFixed(2)} s`;
  ctx.font = "700 10px 'JetBrains Mono', monospace";
  const pwPill = ctx.measureText(pillTxt).width + 14;
  const pxPill = Math.max(padL, Math.min(w - padR - pwPill, cx - pwPill / 2));
  ctx.fillStyle = COLORS.ink;
  drawRoundedRect(ctx, pxPill, 4, pwPill, 20, 5);
  ctx.fill();
  ctx.fillStyle = "#ffffff";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(pillTxt, pxPill + pwPill / 2, 14);

  // Draw active dots on visible traces at current tick
  const drawDot = (x, y, color) => {
    ctx.fillStyle = "#ffffff";
    ctx.beginPath();
    ctx.arc(x, y, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x, y, 3, 0, Math.PI * 2);
    ctx.fill();
  };

  ["rta_tau0", "split_upper", "rta_tau1", "hold"].forEach((key) => {
    if (!waveState.visible[key]) return;
    const tr = sc.traces[key];
    if (waveState.idx < tr.dz_mm.length) {
      const b1 = bands[1];
      const y1 = b1.y0 + b1.bh - (Math.min(tr.dz_mm[waveState.idx], b1.yMax) / b1.yMax) * b1.bh;
      drawDot(cx, y1, COLORS[key]);
      const b2 = bands[2];
      const y2 = b2.y0 + b2.bh - (Math.min(tr.power_w[waveState.idx], b2.yMax) / b2.yMax) * b2.bh;
      drawDot(cx, y2, COLORS[key]);
    }
  });
  ctx.restore();
}

function initWaveControls() {
  document.querySelectorAll("[data-scenario]").forEach((btn) => {
    btn.addEventListener("click", () => {
      waveState.scenario = btn.dataset.scenario;
      waveState.idx = 500;
      document.querySelectorAll("[data-scenario]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      renderWave();
    });
  });

  document.querySelectorAll(".toggle-pill[data-trace]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const k = btn.dataset.trace;
      waveState.visible[k] = !waveState.visible[k];
      btn.setAttribute("aria-pressed", String(waveState.visible[k]));
      renderWave();
    });
  });

  const scrubber = document.getElementById("wave-scrubber");
  scrubber.addEventListener("input", () => {
    waveState.idx = Number(scrubber.value);
    renderWave();
  });

  document.getElementById("btn-tick-prev")?.addEventListener("click", () => {
    waveState.idx = Math.max(0, waveState.idx - 1);
    renderWave();
  });
  document.getElementById("btn-tick-next")?.addEventListener("click", () => {
    if (!DATA) return;
    const maxIdx = DATA.showcase[waveState.scenario].t.length - 1;
    waveState.idx = Math.min(maxIdx, waveState.idx + 1);
    renderWave();
  });

  const canvas = document.getElementById("canvas-wave");
  const handlePointer = (e) => {
    if (!DATA) return;
    const rect = canvas.getBoundingClientRect();
    const relX = (e.clientX - rect.left) / rect.width;
    const padLFrac = 66 / 1060;
    const padRFrac = 20 / 1060;
    const frac = Math.max(0, Math.min(1, (relX - padLFrac) / (1 - padLFrac - padRFrac)));
    const N = DATA.showcase[waveState.scenario].t.length;
    waveState.idx = Math.round(frac * (N - 1));
    renderWave();
  };
  canvas.addEventListener("pointermove", (e) => {
    if (e.buttons === 1 || e.pointerType === "mouse") handlePointer(e);
  });
  canvas.addEventListener("pointerdown", handlePointer);
}

/* ==========================================================================
   TAB 2: 800-Run Industrial Channels & Safety-Compute Frontier
   ========================================================================== */
const chState = { robot: "a3", profile: "urllc_mixed", hoverIdx: -1 };

function renderChannelTab() {
  if (!DATA) return;
  const tbody = document.querySelector("#channel-table tbody");
  const rows = DATA.stochastic[chState.robot][chState.profile];
  const order = ["hold", "rta_tau2", "rta_tau1", "rta_tau0", "split_upper"];

  tbody.innerHTML = order.map((rec) => {
    const r = rows[rec];
    const cls = r.comp_pct === 100 ? "val-good" : (r.comp_pct < 50 ? "val-bad" : "val-warn");
    const locTxt = rec === "split_upper" ? "100%\u2020" : `${r.med_local_pct.toFixed(2)}%`;
    return `<tr>
      <td>${REC_LABELS[rec]}</td>
      <td><span class="pill-val ${cls}">${r.completed}/16 (${r.comp_pct.toFixed(1)}%)</span></td>
      <td>${r.med_surv_s.toFixed(2)} s</td>
      <td>${locTxt}</td>
      <td>${r.med_d_wb_mm.toFixed(1)}</td>
      <td>${r.med_power_w.toFixed(1)}</td>
    </tr>`;
  }).join("");

  document.getElementById("channel-insight").textContent =
    `${PROF_INSIGHTS[chState.profile]} (\u2020Split Upper runs 15 lower-body/waist joints onboard on 100% of ticks, with 0% local fallback on the 14 networked arm joints.)`;

  // Draw Safety-Compute Frontier
  const canvas = document.getElementById("canvas-pareto");
  const { ctx, w, h } = prepCanvas(canvas);
  const padL = 52, padR = 18, padT = 34, padB = 46;
  const pw = w - padL - padR, ph = h - padT - padB;
  const xOf = (v) => padL + (Math.min(v, 72) / 72) * pw;
  const yOf = (v) => padT + ph - (v / 108) * ph;

  ctx.fillStyle = COLORS.plotBg;
  ctx.fillRect(padL, padT, pw, ph);

  ctx.fillStyle = COLORS.ink;
  ctx.font = "700 12.5px Inter, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(`${chState.robot === "a3" ? "AgiBot Expedition A3" : "Unitree G1 (+bal.)"}: Completion vs. local calls`, padL, 15);

  // Grid
  [0, 20, 40, 60, 80, 100].forEach((yv) => {
    const y = yOf(yv);
    ctx.strokeStyle = yv === 100 ? "#94a3b8" : COLORS.grid;
    ctx.lineWidth = yv === 100 ? 1.2 : 1;
    ctx.setLineDash(yv === 100 ? [4, 4] : []);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = COLORS.axis;
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(`${yv}%`, padL - 7, y);
  });
  [0, 10, 20, 30, 40, 50, 60, 70].forEach((xv) => {
    const x = xOf(xv);
    ctx.strokeStyle = COLORS.grid;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
    ctx.fillStyle = COLORS.axis;
    ctx.font = "600 10px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(`${xv}%`, x, padT + ph + 6);
  });

  ctx.strokeStyle = COLORS.gridStrong;
  ctx.strokeRect(padL, padT, pw, ph);

  ctx.fillStyle = COLORS.ink;
  ctx.font = "600 11px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText("Onboard RTA Local Invocation (% of ticks)", padL + pw / 2, h - 10);

  const chStyles = [
    ["spaced_5pct", "#1d6fa5"],
    ["burst_5pct", "#b82e2e"],
    ["tsn_jitter", "#c77b0a"],
    ["urllc_mixed", "#5b4b9e"],
    ["ge_wireless", "#0c806a"],
  ];

  const recKeys = ["hold", "rta_tau2", "rta_tau1", "rta_tau0"];
  const recShort = ["Hold", "\u03c4\u22642", "\u03c4\u22641", "\u03c4=0"];

  // Draw inactive profiles first, then active profile on top
  const sortedStyles = [...chStyles].sort((a, b) => (a[0] === chState.profile ? 1 : b[0] === chState.profile ? -1 : 0));

  let activePts = [];
  let activeColor = "#5b4b9e";

  sortedStyles.forEach(([prof, color]) => {
    const isSel = prof === chState.profile;
    const pts = recKeys.map((r) => {
      const d = DATA.stochastic[chState.robot][prof][r];
      return { x: xOf(d.med_local_pct), y: yOf(d.comp_pct), rec: r, d };
    });
    if (isSel) {
      activePts = pts;
      activeColor = color;
    }
    ctx.save();
    ctx.globalAlpha = isSel ? 1.0 : 0.22;
    ctx.strokeStyle = color;
    ctx.lineWidth = isSel ? 2.8 : 1.4;
    ctx.beginPath();
    pts.forEach(({ x, y }, i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
    ctx.stroke();

    pts.forEach(({ x, y }, idx) => {
      const isHovered = isSel && chState.hoverIdx === idx;
      if (isSel) {
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(x, y, isHovered ? 8 : 6.2, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(x, y, isHovered ? 5.6 : (isSel ? 4.3 : 2.8), 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.restore();
  });

  // Collision-free pill badges for first (Hold) and last (tau=0) points on selected curve
  const drawPointBadge = (x, y, text, color, alignSide) => {
    ctx.save();
    ctx.font = "700 9.5px 'JetBrains Mono', monospace";
    const tw = ctx.measureText(text).width + 10;
    const th = 16;
    let bx = alignSide === "left" ? x - tw - 9 : x + 9;
    let by = y - th / 2;
    if (alignSide === "above-right") {
      bx = x + 6;
      by = y - th - 7;
    } else if (alignSide === "left-clear") {
      bx = x - tw - 11;
      by = y - th / 2 - 2;
    }
    bx = Math.max(padL + 4, Math.min(w - padR - tw - 4, bx));
    by = Math.max(padT + 4, Math.min(padT + ph - th - 4, by));
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, bx, by, tw, th, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + tw / 2, by + th / 2 + 0.5);
    ctx.restore();
  };

  if (activePts.length === 4) {
    const p0 = activePts[0];
    const p3 = activePts[3];
    drawPointBadge(p0.x, p0.y, recShort[0], activeColor, p0.y > padT + ph - 36 ? "above-right" : "right");
    drawPointBadge(p3.x, p3.y, recShort[3], activeColor, p3.x > padL + pw * 0.65 ? "left-clear" : "right");
  }

  // Hover tooltip on selected curve
  if (chState.hoverIdx >= 0 && activePts[chState.hoverIdx]) {
    const pt = activePts[chState.hoverIdx];
    const line1 = REC_LABELS[pt.rec];
    const line2 = `${pt.d.completed}/16 (${pt.d.comp_pct.toFixed(1)}%) \u00b7 ${pt.d.med_local_pct.toFixed(2)}% local`;
    ctx.save();
    ctx.font = "700 10px Inter, sans-serif";
    const w1 = ctx.measureText(line1).width;
    ctx.font = "600 9.5px 'JetBrains Mono', monospace";
    const w2 = ctx.measureText(line2).width;
    const tipW = Math.max(w1, w2) + 18;
    const tipH = 36;
    let tx = pt.x + 12;
    if (tx + tipW > w - padR - 4) tx = pt.x - tipW - 12;
    let ty = pt.y - tipH - 8;
    if (ty < padT + 4) ty = pt.y + 12;
    tx = Math.max(padL + 4, Math.min(w - padR - tipW - 4, tx));
    ty = Math.max(padT + 4, Math.min(padT + ph - tipH - 4, ty));

    ctx.fillStyle = "rgba(12, 34, 56, 0.94)";
    drawRoundedRect(ctx, tx, ty, tipW, tipH, 6);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = "700 10px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(line1, tx + 9, ty + 12);
    ctx.fillStyle = "#bae6fd";
    ctx.font = "600 9.5px 'JetBrains Mono', monospace";
    ctx.fillText(line2, tx + 9, ty + 25);
    ctx.restore();
  }

  // Compact Legend Card in lower-right
  const legW = 134, legH = 94;
  const legX = w - padR - legW - 8;
  const legY = padT + ph - legH - 8;
  ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
  ctx.strokeStyle = COLORS.gridStrong;
  ctx.lineWidth = 1;
  drawRoundedRect(ctx, legX, legY, legW, legH, 6);
  ctx.fill();
  ctx.stroke();

  chStyles.forEach(([prof, color], i) => {
    const isSel = prof === chState.profile;
    const ly = legY + 14 + i * 16.5;
    ctx.save();
    ctx.globalAlpha = isSel ? 1 : 0.45;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(legX + 12, ly, isSel ? 4 : 3, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = isSel ? COLORS.ink : COLORS.axis;
    ctx.font = isSel ? "700 10px Inter, sans-serif" : "500 10px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(PROF_LABELS[prof], legX + 22, ly);
    ctx.restore();
  });
}

function initChannelControls() {
  document.querySelectorAll("[data-ch-robot]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chState.robot = btn.dataset.chRobot;
      chState.hoverIdx = -1;
      document.querySelectorAll("[data-ch-robot]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      renderChannelTab();
    });
  });
  document.querySelectorAll("[data-ch-prof]").forEach((btn) => {
    btn.addEventListener("click", () => {
      chState.profile = btn.dataset.chProf;
      chState.hoverIdx = -1;
      document.querySelectorAll("[data-ch-prof]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      renderChannelTab();
    });
  });

  const canvas = document.getElementById("canvas-pareto");
  if (canvas) {
    const recKeys = ["hold", "rta_tau2", "rta_tau1", "rta_tau0"];
    canvas.addEventListener("pointermove", (e) => {
      if (!DATA) return;
      const rect = canvas.getBoundingClientRect();
      const w = Number(canvas.dataset.cssWidth || 520);
      const h = Number(canvas.dataset.cssHeight || 350);
      const mx = ((e.clientX - rect.left) / rect.width) * w;
      const my = ((e.clientY - rect.top) / rect.height) * h;
      const padL = 52, padR = 18, padT = 34, padB = 46;
      const pw = w - padL - padR, ph = h - padT - padB;
      const xOf = (v) => padL + (Math.min(v, 72) / 72) * pw;
      const yOf = (v) => padT + ph - (v / 108) * ph;

      let bestIdx = -1, bestDist = 22;
      recKeys.forEach((r, idx) => {
        const d = DATA.stochastic[chState.robot][chState.profile][r];
        const dist = Math.hypot(mx - xOf(d.med_local_pct), my - yOf(d.comp_pct));
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = idx;
        }
      });
      if (bestIdx !== chState.hoverIdx) {
        chState.hoverIdx = bestIdx;
        canvas.style.cursor = bestIdx >= 0 ? "pointer" : "default";
        renderChannelTab();
      }
    });
    canvas.addEventListener("pointerleave", () => {
      if (chState.hoverIdx !== -1) {
        chState.hoverIdx = -1;
        canvas.style.cursor = "default";
        renderChannelTab();
      }
    });
  }
}

/* ==========================================================================
   TAB 3: Sustained Delay Cliff vs. Fixed-Torso Arm
   ========================================================================== */
function renderDelayTab() {
  if (!DATA) return;
  const slider = document.getElementById("delay-slider");
  const dTicks = Number(slider.value);
  const dMs = dTicks * 20;
  document.getElementById("delay-label").textContent = `${dMs} ms (${dTicks} tick${dTicks === 1 ? "" : "s"})`;

  document.querySelectorAll(".delay-stop[data-delay-idx]").forEach((btn) => {
    btn.setAttribute("aria-pressed", String(Number(btn.dataset.delayIdx) === dTicks));
  });

  const findWB = (rob, rec, ms) =>
    DATA.delay_wb.find((r) => r.robot === rob && r.receiver === rec && r.delay_ms === ms);

  const a3Hold = findWB("a3", "hold", dMs);
  const a3Split = findWB("a3", "split_upper", dMs);
  const g1Hold = findWB("g1", "hold", dMs);
  const g1Split = findWB("g1", "split_upper", dMs);
  const arm = DATA.delay_arm.find((r) => r.delay_ms === dMs);

  const mkCard = (title, row, isArm = false) => {
    if (!row) return `<article class="delay-card"><h4>${title}</h4><p>No archived run at ${dMs} ms.</p></article>`;
    const ok = isArm || row.completed;
    const cls = isArm ? "card-arm" : (ok ? "card-safe" : "card-collapsed");
    const badge = isArm
      ? `<span class="badge badge-blue">${row.surv_s.toFixed(2)} s recorded</span>`
      : ok
        ? `<span class="badge badge-green">${row.surv_s.toFixed(2)} s completed</span>`
        : `<span class="badge badge-red">Threshold @ ${row.surv_s.toFixed(2)} s</span>`;
    if (isArm) {
      return `<article class="delay-card ${cls}">
        <div class="delay-card-head"><h4>${title}</h4>${badge}</div>
        <div class="delay-metrics">
          <div><span class="dm-k">Wrist Dev. D</span><span class="dm-v">${row.d_wrist_mm} mm</span></div>
          <div><span class="dm-k">P95 Wrist</span><span class="dm-v">${row.p95_wrist_mm} mm</span></div>
          <div><span class="dm-k">Balance Risk</span><span class="dm-v">Hidden</span></div>
          <div><span class="dm-k">Power Surge</span><span class="dm-v">Unmodeled</span></div>
        </div>
      </article>`;
    }
    return `<article class="delay-card ${cls}">
      <div class="delay-card-head"><h4>${title}</h4>${badge}</div>
      <div class="delay-metrics">
        <div><span class="dm-k">Survival Time</span><span class="dm-v">${row.surv_s.toFixed(2)} s</span></div>
        <div><span class="dm-k">Pos. Power P+</span><span class="dm-v">${row.power_w.toFixed(1)} W</span></div>
        <div><span class="dm-k">Torque Jitter</span><span class="dm-v">${row.torque_jitter.toFixed(2)} N&middot;m</span></div>
        <div><span class="dm-k">Peak Tilt</span><span class="dm-v">${row.max_tilt_deg.toFixed(1)}&deg;</span></div>
      </div>
    </article>`;
  };

  document.getElementById("delay-cards").innerHTML = [
    mkCard("AgiBot A3 Edge Hold", a3Hold),
    mkCard("AgiBot A3 Split Upper", a3Split),
    mkCard("Unitree G1 Edge Hold", g1Hold),
    mkCard("Unitree G1 Split Upper", g1Split),
    mkCard("A3 7-DOF Fixed Arm", arm, true),
  ].join("");

  // Draw 2-panel Survival Time + Log Mechanical Power chart
  const canvas = document.getElementById("canvas-delay");
  const { ctx, w, h } = prepCanvas(canvas);
  const delays = [0, 20, 40, 60, 80];

  // Shared top legend bar (dynamically centered)
  const legItems = [
    { label: "A3 Edge Hold", color: COLORS.a3, dash: null },
    { label: "A3 Split Upper", color: COLORS.a3, dash: [6, 4] },
    { label: "G1 Edge Hold", color: COLORS.g1, dash: null },
    { label: "G1 Split Upper", color: COLORS.g1, dash: [6, 4] },
  ];
  ctx.font = "600 11px Inter, sans-serif";
  const itemWidths = legItems.map((it) => 28 + ctx.measureText(it.label).width);
  const gapLeg = 26;
  const totalLegW = itemWidths.reduce((a, b) => a + b, 0) + gapLeg * (legItems.length - 1);
  let lx = (w - totalLegW) / 2;
  legItems.forEach((it, idx) => {
    ctx.save();
    ctx.strokeStyle = it.color;
    ctx.lineWidth = 2.4;
    if (it.dash) ctx.setLineDash(it.dash);
    ctx.beginPath();
    ctx.moveTo(lx, 14);
    ctx.lineTo(lx + 22, 14);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = COLORS.ink;
    ctx.font = "600 11px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(it.label, lx + 28, 14);
    ctx.restore();
    lx += itemWidths[idx] + gapLeg;
  });

  const drawPanel = (x0, pw, title, yLabel, isLog, yMax, series) => {
    const padT = 52, padB = 38, ph = h - padT - padB;
    const xOf = (ms) => x0 + 22 + (ms / 80) * (pw - 44);
    const yOf = (v) => {
      if (isLog) {
        const lo = Math.log10(10), hi = Math.log10(6000);
        const lv = Math.log10(Math.max(10, v));
        return padT + ph - ((lv - lo) / (hi - lo)) * ph;
      }
      return padT + ph - (v / yMax) * ph;
    };

    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(x0, padT, pw, ph);

    // Active delay vertical highlight
    ctx.fillStyle = "rgba(22, 86, 130, 0.10)";
    ctx.fillRect(xOf(dMs) - 16, padT, 32, ph);
    ctx.strokeStyle = "rgba(22, 86, 130, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xOf(dMs), padT);
    ctx.lineTo(xOf(dMs), padT + ph);
    ctx.stroke();

    ctx.fillStyle = COLORS.ink;
    ctx.font = "700 12px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(title, x0, 36);

    // Y axis title
    ctx.save();
    ctx.translate(x0 - 44, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = COLORS.ink;
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    const yTicks = isLog ? [10, 50, 200, 1000, 4000] : [0, 50, 100, 148.2];
    yTicks.forEach((tv) => {
      const y = yOf(tv);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(x0, y); ctx.lineTo(x0 + pw, y); ctx.stroke();
      ctx.fillStyle = COLORS.axis;
      ctx.font = "600 10px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(String(tv), x0 - 7, y);
    });

    delays.forEach((ms) => {
      const x = xOf(ms);
      ctx.fillStyle = ms === dMs ? COLORS.a3 : COLORS.axis;
      ctx.font = ms === dMs ? "700 10.5px 'JetBrains Mono', monospace" : "600 10px 'JetBrains Mono', monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${ms} ms`, x, padT + ph + 8);
    });

    ctx.strokeStyle = COLORS.gridStrong;
    ctx.strokeRect(x0, padT, pw, ph);

    series.forEach(({ color, dash, vals }) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.4;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      vals.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const x = xOf(delays[i]), y = yOf(v);
        if (i === 0 || !Number.isFinite(vals[i - 1])) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      vals.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const active = delays[i] === dMs;
        if (active) {
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(xOf(delays[i]), yOf(v), 6.5, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(xOf(delays[i]), yOf(v), active ? 4.6 : 3.2, 0, Math.PI * 2);
        ctx.fill();
      });
      ctx.restore();
    });
  };

  const getSeries = (metric) => [
    { color: COLORS.a3, dash: null, vals: delays.map((m) => findWB("a3", "hold", m)?.[metric]) },
    { color: COLORS.a3, dash: [6, 4], vals: delays.map((m) => findWB("a3", "split_upper", m)?.[metric]) },
    { color: COLORS.g1, dash: null, vals: delays.map((m) => findWB("g1", "hold", m)?.[metric]) },
    { color: COLORS.g1, dash: [6, 4], vals: delays.map((m) => findWB("g1", "split_upper", m)?.[metric]) },
  ];

  drawPanel(62, 438, "(a) Whole-Body Survival Time (s)", "Survival (s)", false, 160, getSeries("surv_s"));
  drawPanel(592, 444, "(b) Mean Positive Power P+ (W, log scale, surviving window)", "Power P+ (W)", true, 6000, getSeries("power_w"));
}

/* ==========================================================================
   TAB 4: Support-Phase Fall Enrichment & CPU Tail Latency CCDF
   ========================================================================== */
function renderSupportLatencyTab() {
  if (!DATA) return;

  // Panel A: Support-Phase Fall Localization
  {
    const canvas = document.getElementById("canvas-support");
    const { ctx, w, h } = prepCanvas(canvas);
    const padL = 50, padR = 16, padT = 36, padB = 58;
    const pw = w - padL - padR, ph = h - padT - padB;
    const yOf = (v) => padT + ph - (v / 78) * ph;

    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(padL, padT, pw, ph);

    ctx.fillStyle = COLORS.ink;
    ctx.font = "700 12px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("(a) Pooled torso stops vs. planned phase duration", padL, 16);

    [0, 20, 40, 60].forEach((yv) => {
      const y = yOf(yv);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillStyle = COLORS.axis;
      ctx.font = "600 10px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${yv}%`, padL - 7, y);
    });

    ctx.strokeStyle = COLORS.gridStrong;
    ctx.strokeRect(padL, padT, pw, ph);

    const a3 = DATA.support.a3;
    const g1 = DATA.support.g1;
    const groups = [
      { name: "Transition (\u00b10.4s)", k: "transition" },
      { name: "Interior Single-Sup.", k: "single_support" },
      { name: "Interior Double-Sup.", k: "double_support" },
    ];
    const barDefs = [
      { label: "A3 Time", color: "#a8c6dc", val: (k) => a3.time_share_pct[k] },
      { label: "A3 stops (n=105)", color: "#165682", val: (k) => (100 * a3.falls[k]) / a3.falls.total },
      { label: "G1 Time", color: "#f2c8ad", val: (k) => g1.time_share_pct[k] },
      { label: "G1 stops (n=43)", color: "#c25313", val: (k) => (100 * g1.falls[k]) / g1.falls.total },
    ];

    const gw = pw / 3;
    const bw = Math.min(26, (gw - 28) / 4);
    groups.forEach((g, gi) => {
      const gx = padL + gi * gw + (gw - 4 * bw - 9) / 2;
      barDefs.forEach((bd, bi) => {
        const v = bd.val(g.k);
        const bx = gx + bi * (bw + 3);
        const by = yOf(v);
        ctx.fillStyle = bd.color;
        drawTopRoundedBar(ctx, bx, by, bw, padT + ph - by, 3);

        // Crisp value labels above Interior Single-Support bars (key finding)
        if (g.k === "single_support") {
          ctx.fillStyle = bi === 1 ? COLORS.a3 : (bi === 3 ? COLORS.g1 : COLORS.axis);
          ctx.font = (bi === 1 || bi === 3) ? "700 9px 'JetBrains Mono', monospace" : "600 8.5px 'JetBrains Mono', monospace";
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(`${v.toFixed(1)}%`, bx + bw / 2, by - 3);
        }
      });
      ctx.fillStyle = COLORS.ink;
      ctx.font = "600 10.5px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(g.name, padL + gi * gw + gw / 2, padT + ph + 8);
    });

    // Callout pill above single-support
    const callX = padL + gw * 1.5;
    const boxW = 152, boxH = 38;
    ctx.fillStyle = "rgba(255, 255, 255, 0.96)";
    ctx.strokeStyle = COLORS.gridStrong;
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, callX - boxW / 2, yOf(66), boxW, boxH, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = COLORS.a3;
    ctx.font = "800 10.5px 'JetBrains Mono', monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`A3: ${a3.ss_enrichment}\u00d7 pooled SS`, callX, yOf(66) + 12.5);
    ctx.fillStyle = COLORS.g1;
    ctx.font = "700 10px 'JetBrains Mono', monospace";
    ctx.fillText(`G1: ${g1.ss_enrichment}\u00d7 pooled SS`, callX, yOf(66) + 27);

    // Dynamically centered single-row legend
    ctx.font = "600 10px Inter, sans-serif";
    const legGap = 14;
    const legWidths = barDefs.map((bd) => 14 + ctx.measureText(bd.label).width);
    const totalW = legWidths.reduce((a, b) => a + b, 0) + legGap * (barDefs.length - 1);
    let lx = padL + (pw - totalW) / 2;
    const ly = h - 20;
    barDefs.forEach((bd, i) => {
      ctx.fillStyle = bd.color;
      drawRoundedRect(ctx, lx, ly - 5, 10, 10, 2);
      ctx.fill();
      ctx.fillStyle = COLORS.axis;
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(bd.label, lx + 14, ly);
      lx += legWidths[i] + legGap;
    });
  }

  // Panel B: Log-Log CPU Latency CCDF
  {
    const canvas = document.getElementById("canvas-latency");
    const { ctx, w, h } = prepCanvas(canvas);
    const padL = 52, padR = 18, padT = 36, padB = 58;
    const pw = w - padL - padR, ph = h - padT - padB;
    const xMin = Math.log10(0.015), xMax = Math.log10(30);
    const yMin = Math.log10(1e-4), yMax = Math.log10(1.2);
    const xOf = (v) => padL + ((Math.log10(Math.max(0.015, v)) - xMin) / (xMax - xMin)) * pw;
    const yOf = (v) => padT + ph - ((Math.log10(Math.max(1e-4, v)) - yMin) / (yMax - yMin)) * ph;

    ctx.fillStyle = COLORS.plotBg;
    ctx.fillRect(padL, padT, pw, ph);

    ctx.fillStyle = COLORS.ink;
    ctx.font = "700 12px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("(b) Desktop AMD64 CPU Inference Tail CCDF (7,409 Ticks)", padL, 16);

    [1, 0.1, 0.01, 0.001, 0.0001].forEach((yv, idx) => {
      const y = yOf(yv);
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillStyle = COLORS.axis;
      ctx.font = "600 10px 'JetBrains Mono', monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(["10\u2070", "10\u207b\u00b9", "10\u207b\u00b2", "10\u207b\u00b3", "10\u207b\u2074"][idx], padL - 7, y);
    });
    [0.02, 0.1, 1, 10, 20].forEach((xv) => {
      const x = xOf(xv);
      ctx.strokeStyle = xv === 20 ? COLORS.hold : COLORS.grid;
      ctx.setLineDash(xv === 20 ? [4, 3] : []);
      ctx.lineWidth = xv === 20 ? 1.8 : 1;
      ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, padT + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
      ctx.fillStyle = xv === 20 ? COLORS.hold : COLORS.axis;
      ctx.font = xv === 20 ? "700 9.5px 'JetBrains Mono', monospace" : "600 9.5px 'JetBrains Mono', monospace";
      ctx.textAlign = xv === 10 ? "right" : (xv === 20 ? "left" : "center");
      ctx.textBaseline = "top";
      const labelX = xv === 10 ? x + 4 : (xv === 20 ? x - 10 : x);
      ctx.fillText(xv === 20 ? "20ms" : `${xv} ms`, labelX, padT + ph + 8);
    });

    ctx.strokeStyle = COLORS.gridStrong;
    ctx.strokeRect(padL, padT, pw, ph);

    ctx.fillStyle = COLORS.ink;
    ctx.font = "600 10.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Single-tick desktop CPU inference time (ms)", padL + pw / 2, h - 14);

    // 50 Hz budget callout
    const bLbl = "50 Hz Budget (20 ms)";
    ctx.font = "700 10px Inter, sans-serif";
    const bwLbl = ctx.measureText(bLbl).width + 12;
    ctx.fillStyle = "rgba(254, 242, 242, 0.94)";
    ctx.strokeStyle = "rgba(184, 46, 46, 0.35)";
    drawRoundedRect(ctx, xOf(20) - bwLbl - 8, padT + 8, bwLbl, 19, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#9f2020";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(bLbl, xOf(20) - 14, padT + 17.5);

    const curveSpecs = [
      ["A3_final__NumPy-FP32-1T", "A3 NumPy-1T", "#165682", null],
      ["A3_final__PyTorch-CPU-1T", "A3 PyTorch-1T", "#165682", [5, 3]],
      ["G1_final__NumPy-FP32-1T", "G1 NumPy-1T", "#c25313", null],
      ["G1_final__PyTorch-CPU-1T", "G1 PyTorch-1T", "#c25313", [5, 3]],
    ];

    curveSpecs.forEach(([key, , color, dash]) => {
      const pts = DATA.latency_ccdf[key];
      if (!pts) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.1;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      pts.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(xOf(x), yOf(y)) : ctx.lineTo(xOf(x), yOf(y))));
      ctx.stroke();
      ctx.restore();
    });

    // Legend card
    const legW = 138, legH = 98;
    const legX = xOf(20) - legW - 10;
    const legY = padT + 36;
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    ctx.strokeStyle = COLORS.gridStrong;
    ctx.lineWidth = 1;
    drawRoundedRect(ctx, legX, legY, legW, legH, 6);
    ctx.fill();
    ctx.stroke();

    curveSpecs.forEach(([, label, color, dash], idx) => {
      const ly = legY + 15 + idx * 17;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath(); ctx.moveTo(legX + 10, ly); ctx.lineTo(legX + 30, ly); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = COLORS.ink;
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText(label, legX + 36, ly);
      ctx.restore();
    });

    // Plot G1 ONNXRT-1T exact quantile diamond markers (matching Fig. 6b)
    const onnxRow = DATA.latency_summary.find((r) => String(r.backend || "").toLowerCase().includes("onnx"));
    if (onnxRow) {
      const qPts = [
        [onnxRow.median_ms, 0.5],
        [onnxRow.p95_ms, 0.05],
        [onnxRow.p99_ms, 0.01],
        [onnxRow.p999_ms, 0.001],
      ];
      qPts.forEach(([xv, yv]) => {
        const cx = xOf(xv), cy = yOf(yv);
        ctx.fillStyle = COLORS.rta_tau0;
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx, cy - 5.2);
        ctx.lineTo(cx + 5.2, cy);
        ctx.lineTo(cx, cy + 5.2);
        ctx.lineTo(cx - 5.2, cy);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      });
      const ly = legY + 15 + 4 * 17;
      ctx.fillStyle = COLORS.rta_tau0;
      ctx.beginPath();
      ctx.moveTo(legX + 20, ly - 4.4);
      ctx.lineTo(legX + 24.4, ly);
      ctx.lineTo(legX + 20, ly + 4.4);
      ctx.lineTo(legX + 15.6, ly);
      ctx.closePath();
      ctx.fill();
      ctx.fillStyle = COLORS.ink;
      ctx.font = "600 10px Inter, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillText("G1 ONNXRT-1T", legX + 36, ly);
    }
  }

  // Fill latency table
  const tbody = document.querySelector("#latency-table tbody");
  const rows = Array.isArray(DATA.latency_summary) ? DATA.latency_summary : [];

  tbody.innerHTML = rows.map((r) => {
    const p999 = Number(r.p999_ms ?? 0);
    const headroom = Number(r.budget_20ms_headroom_pct ?? (100 * (1 - p999 / 20))).toFixed(2);
    const name = `${(r.model || "").replace("_final", " Final")} \u00b7 ${r.backend || ""}`;
    return `<tr>
      <td>${name}</td>
      <td>${Number(r.mean_ms).toFixed(3)}</td>
      <td>${Number(r.p95_ms).toFixed(3)}</td>
      <td>${Number(r.p99_ms).toFixed(3)}</td>
      <td><span class="pill-val val-good">${p999.toFixed(3)}</span></td>
      <td>${Number(r.max_ms).toFixed(3)}</td>
      <td class="val-good">${headroom}%</td>
    </tr>`;
  }).join("");
}

/* ==========================================================================
   Archive DOI & BibTeX Copy Controls + Syntax Highlighting
   ========================================================================== */
const BIBTEX_ENTRIES = {
  software: `@software{li2026humanoid_command_age_code,
  title     = {Humanoid Command-Age Benchmark: Communications-Aware Whole-Body Digital Twin and Runtime Assurance},
  author    = {Li, Liang and Xie, Yuhang and Wang, Zhengrong and Fei, Haolin},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24693296},
  url       = {https://doi.org/10.5281/zenodo.24693296}
}`,
  dataset: `@dataset{li2026humanoid_command_age_rta,
  author    = {Li, Liang and Xie, Yuhang and Wang, Zhengrong and Fei, Haolin},
  title     = {Communications-Aware Whole-Body Digital Twin and Command-Age Runtime Assurance for Networked Humanoid Control (Benchmark Archive)},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.24693296},
  url       = {https://doi.org/10.5281/zenodo.24693296}
}`,
};

function highlightBibtex(raw) {
  const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return raw
    .split("\n")
    .map((line) => {
      const mHead = line.match(/^(@\w+)\{([^,]+),$/);
      if (mHead) {
        return `<span class="tok-type">${esc(mHead[1])}</span>{<span class="tok-cite">${esc(mHead[2])}</span>,`;
      }
      const mField = line.match(/^(\s+)(\w+)(\s*=\s*)(.+)$/);
      if (mField) {
        return `${mField[1]}<span class="tok-key">${esc(mField[2])}</span>${esc(mField[3])}<span class="tok-val">${esc(mField[4])}</span>`;
      }
      return esc(line);
    })
    .join("\n");
}

function initArchiveCopy() {
  let activeBibKind = "software";
  const bibCode = document.getElementById("bibtex-code");

  const renderBib = () => {
    if (!bibCode) return;
    bibCode.innerHTML = highlightBibtex(BIBTEX_ENTRIES[activeBibKind]);
  };
  renderBib();

  document.querySelectorAll(".bib-switch-btn[data-bib-kind]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeBibKind = btn.dataset.bibKind || "software";
      document.querySelectorAll(".bib-switch-btn[data-bib-kind]").forEach((b) =>
        b.setAttribute("aria-pressed", String(b === btn))
      );
      renderBib();
    });
  });

  const copyText = async (text, btn) => {
    const orig = btn.dataset.origLabel || btn.textContent;
    btn.dataset.origLabel = orig;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.style.cssText = "position:fixed;opacity:0;";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      btn.textContent = "Copied!";
      btn.classList.add("is-copied");
      clearTimeout(Number(btn.dataset.copyTimer || 0));
      btn.dataset.copyTimer = String(
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove("is-copied");
        }, 1800)
      );
    } catch {
      btn.textContent = "Copy failed";
    }
  };

  const btnDoi = document.getElementById("btn-copy-doi");
  btnDoi?.addEventListener("click", () => {
    copyText(btnDoi.dataset.copyText || "10.5281/zenodo.24693296", btnDoi);
  });

  const btnBib = document.getElementById("btn-copy-bibtex");
  btnBib?.addEventListener("click", () => {
    copyText(BIBTEX_ENTRIES[activeBibKind], btnBib);
  });
}

/* ==========================================================================
   Bootstrap
   ========================================================================== */
async function boot() {
  initHeaderAndNav();
  initVideos();
  initLightbox();
  initArchiveCopy();
  initWaveControls();
  initChannelControls();

  const delaySlider = document.getElementById("delay-slider");
  delaySlider.addEventListener("input", renderDelayTab);
  document.querySelectorAll(".delay-stop[data-delay-idx]").forEach((btn) => {
    btn.addEventListener("click", () => {
      delaySlider.value = btn.dataset.delayIdx;
      renderDelayTab();
    });
  });

  // Allow direct clicking on any delay column (0..80 ms) in either panel of #canvas-delay
  const delayCanvas = document.getElementById("canvas-delay");
  delayCanvas?.addEventListener("pointerdown", (e) => {
    const rect = delayCanvas.getBoundingClientRect();
    const w = Number(delayCanvas.dataset.cssWidth || 1060);
    const mx = ((e.clientX - rect.left) / rect.width) * w;
    const panels = [
      { x0: 62, pw: 438 },
      { x0: 592, pw: 444 },
    ];
    for (const p of panels) {
      if (mx >= p.x0 && mx <= p.x0 + p.pw) {
        const frac = (mx - (p.x0 + 22)) / (p.pw - 44);
        const idx = Math.max(0, Math.min(4, Math.round(frac * 4)));
        delaySlider.value = String(idx);
        renderDelayTab();
        break;
      }
    }
  });

  initTabs((panelId) => {
    if (panelId === "panel-wave") renderWave();
    if (panelId === "panel-channel") renderChannelTab();
    if (panelId === "panel-delay") renderDelayTab();
    if (panelId === "panel-support") renderSupportLatencyTab();
  });

  try {
    const res = await fetch("/data/benchmark_data.json");
    DATA = await res.json();
    renderWave();
    renderChannelTab();
    renderDelayTab();
    renderSupportLatencyTab();
  } catch (err) {
    console.error("Failed to load benchmark_data.json:", err);
  }
}

boot();
