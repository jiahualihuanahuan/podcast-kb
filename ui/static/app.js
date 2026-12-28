(() => {
  "use strict";

  const PALETTE = [
    "#8c6742", // Northyard bronze
    "#4c6b50", // sage
    "#4a647c", // slate blue
    "#9a4b3f", // terracotta
    "#a47e3b", // ochre
    "#6d5478", // muted plum
    "#3f726b", // deep teal
    "#7c5a4a", // umber
  ];

  const state = {
    digest: null,
    clusters: null,
    weights: null,
    signals: [],
    activeClusterId: null, // null = all
    view: { scale: 1, tx: 0, ty: 0 },
    dragging: false,
    dragStart: { x: 0, y: 0, tx: 0, ty: 0 },
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function clusterColor(cid) {
    if (cid === -1) return "var(--color-muted)";
    return PALETTE[Math.abs(cid) % PALETTE.length];
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  // Theme toggle (light / dark matching Northyard html[data-theme])
  function initTheme() {
    const saved = localStorage.getItem("podcast_kb_theme") || "light";
    applyTheme(saved);
    $("theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      localStorage.setItem("podcast_kb_theme", next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("theme-label").textContent = theme === "dark" ? "浅色" : "深色";
  }

  // API helpers
  async function fetchJson(url, opts) {
    const res = await fetch(url, opts);
    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`${res.status}: ${errText}`);
    }
    return res.json();
  }

  async function submitFeedback(payload, btn) {
    if (btn) btn.disabled = true;
    try {
      const res = await fetchJson("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const label = payload.vote === "useful" ? "已标记为「有用」" : "已标记为「无用」";
      showToast(`${label} · 主题权重已更新`);
      await Promise.all([loadDigest($("digest-date-input").value || null), loadClusters(), loadWeights(), loadSignals()]);
      return res;
    } catch (err) {
      showToast("提交反馈失败: " + err.message);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // 1. Daily Digest
  async function loadDigest(dateOverride = null) {
    const url = dateOverride ? `/api/digest/today?date=${encodeURIComponent(dateOverride)}` : "/api/digest/today";
    const data = await fetchJson(url);
    state.digest = data;
    renderDigest(data);
  }

  function renderDigest(data) {
    $("stat-date").textContent = data.digest_date || "—";
    $("stat-items").textContent = String(data.item_count || 0);
    if (!$("digest-date-input").value && data.digest_date) {
      $("digest-date-input").value = data.digest_date;
    }

    const metaEl = $("digest-meta");
    if (data.status !== "ok") {
      metaEl.innerHTML = `<span class="meta-pill">状态: 等待简报产出</span>`;
      $("digest-brief-box").classList.add("hidden");
      $("digest-items").innerHTML = "";
      $("digest-empty").classList.remove("hidden");
      return;
    }

    $("digest-empty").classList.add("hidden");
    const dayBadge = data.is_today ? "今日最新" : `最近一期 (${escapeHtml(data.digest_date)})`;
    metaEl.innerHTML = [
      `<span class="meta-pill">${dayBadge}</span>`,
      `<span class="meta-pill">来源: ${escapeHtml(data.source || "sqlite")}</span>`,
      data.model_used ? `<span class="meta-pill">模型: ${escapeHtml(data.model_used)}</span>` : "",
    ].join("");

    if (data.brief_zh) {
      $("digest-brief-box").classList.remove("hidden");
      $("digest-brief-text").textContent = data.brief_zh;
    } else {
      $("digest-brief-box").classList.add("hidden");
    }

    const tagsMeta = data.tags_meta || {};
    const container = $("digest-items");
    container.innerHTML = "";
    for (const item of data.items || []) {
      const card = document.createElement("article");
      card.className = "digest-card";
      const fb = item.feedback || { useful: 0, not_useful: 0 };
      const tagsHtml = (item.matched_tags || [])
        .map((tid) => {
          const zh = tagsMeta[tid]?.label_zh || tid;
          const w = item.topic_weights?.[tid] ?? data.weights?.[tid] ?? 1.0;
          return `<span class="tag-pill">${escapeHtml(zh)}<span class="tag-w">${Number(w).toFixed(2)}×</span></span>`;
        })
        .join("");

      card.innerHTML = `
        <div>
          <h3 class="card-title">${escapeHtml(item.title)}</h3>
          ${item.filename ? `<div class="card-filename">${escapeHtml(item.filename)}</div>` : ""}
          ${tagsHtml ? `<div class="tag-row">${tagsHtml}</div>` : ""}
          ${item.why_it_matters ? `<p class="card-why">${escapeHtml(item.why_it_matters)}</p>` : ""}
          ${item.snippet ? `<p class="card-snippet">${escapeHtml(item.snippet)}</p>` : ""}
        </div>
        <div class="feedback-bar">
          <span class="muted-small">${item.relevance_score ? `相关度 ${Number(item.relevance_score).toFixed(2)}` : "简报条目"}</span>
          <div class="vote-group">
            <button type="button" class="vote-btn useful tap" data-vote="useful">
              有用 <span class="vote-count">${fb.useful}</span>
            </button>
            <button type="button" class="vote-btn not-useful tap" data-vote="not_useful">
              无用 <span class="vote-count">${fb.not_useful}</span>
            </button>
          </div>
        </div>
      `;

      card.querySelectorAll(".vote-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          submitFeedback(
            {
              target_type: "digest_item",
              target_id: String(item.id),
              topic_ids: item.matched_tags || [],
              vote: btn.dataset.vote,
              title: item.title || "",
            },
            btn
          );
        });
      });
      container.appendChild(card);
    }
  }

  // 2. UMAP / HDBSCAN Cluster Map
  async function loadClusters() {
    const data = await fetchJson("/api/clusters");
    state.clusters = data;
    renderClusters(data);
  }

  function renderClusters(data) {
    $("stat-clusters").textContent = String(data.cluster_count || 0);
    const metaEl = $("cluster-meta");

    if (data.status !== "ok" || !data.points || data.points.length === 0) {
      metaEl.innerHTML = `<span class="meta-pill">状态: 等待聚类数据</span>`;
      $("cluster-workspace").classList.add("hidden");
      $("cluster-empty").classList.remove("hidden");
      return;
    }

    $("cluster-empty").classList.add("hidden");
    $("cluster-workspace").classList.remove("hidden");
    metaEl.innerHTML = [
      `<span class="meta-pill">算法: ${escapeHtml(data.method || "umap_hdbscan")}</span>`,
      `<span class="meta-pill">主题簇: ${data.cluster_count}</span>`,
      `<span class="meta-pill">数据点: ${data.point_count}</span>`,
      data.noise_count ? `<span class="meta-pill">离群/噪声: ${data.noise_count}</span>` : "",
      `<span class="meta-pill">来源: ${escapeHtml(data.source || "json")}</span>`,
    ].join("");

    renderLegend(data.clusters);
    renderClusterSvg(data);
    renderClusterCards(data.clusters);
  }

  function setActiveCluster(cid) {
    state.activeClusterId = state.activeClusterId === cid ? null : cid;
    if (state.clusters) {
      renderLegend(state.clusters.clusters);
      renderClusterSvg(state.clusters);
      renderClusterCards(state.clusters.clusters);
    }
  }

  function renderLegend(clusters) {
    const el = $("cluster-legend");
    el.innerHTML = "";

    const allBtn = document.createElement("button");
    allBtn.type = "button";
    allBtn.className = "legend-pill tap" + (state.activeClusterId === null ? " active" : "");
    allBtn.textContent = "全部主题";
    allBtn.addEventListener("click", () => {
      state.activeClusterId = null;
      renderLegend(clusters);
      renderClusterSvg(state.clusters);
      renderClusterCards(clusters);
    });
    el.appendChild(allBtn);

    for (const c of clusters) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "legend-pill tap" + (state.activeClusterId === c.cluster_id ? " active" : "");
      const dotClass = c.is_noise ? "legend-dot noise" : "legend-dot";
      btn.innerHTML = `<span class="${dotClass}" style="background:${clusterColor(c.cluster_id)}"></span>${escapeHtml(c.label)} (${c.point_count})`;
      btn.addEventListener("click", () => setActiveCluster(c.cluster_id));
      el.appendChild(btn);
    }
  }

  function renderClusterSvg(data) {
    const svg = $("cluster-svg");
    const tooltip = $("map-tooltip");
    const W = 800;
    const H = 480;
    const PAD = 48;

    const xs = data.points.map((p) => p.x);
    const ys = data.points.map((p) => p.y);
    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    let minY = Math.min(...ys);
    let maxY = Math.max(...ys);
    if (minX === maxX) { minX -= 1; maxX += 1; }
    if (minY === maxY) { minY -= 1; maxY += 1; }

    const sx = (x) => PAD + ((x - minX) / (maxX - minX)) * (W - PAD * 2);
    const sy = (y) => H - PAD - ((y - minY) / (maxY - minY)) * (H - PAD * 2);

    const ns = "http://www.w3.org/2000/svg";
    svg.innerHTML = "";

    const g = document.createElementNS(ns, "g");
    g.setAttribute("id", "cluster-viewport");
    g.setAttribute(
      "transform",
      `translate(${state.view.tx}, ${state.view.ty}) scale(${state.view.scale})`
    );

    // Subtle editorial grid lines
    for (let i = 0; i <= 4; i++) {
      const gx = PAD + (i / 4) * (W - PAD * 2);
      const gy = PAD + (i / 4) * (H - PAD * 2);
      const lx = document.createElementNS(ns, "line");
      lx.setAttribute("x1", String(gx));
      lx.setAttribute("x2", String(gx));
      lx.setAttribute("y1", String(PAD));
      lx.setAttribute("y2", String(H - PAD));
      lx.setAttribute("stroke", "var(--color-line)");
      lx.setAttribute("stroke-width", "0.75");
      lx.setAttribute("stroke-dasharray", "3 4");
      g.appendChild(lx);

      const ly = document.createElementNS(ns, "line");
      ly.setAttribute("x1", String(PAD));
      ly.setAttribute("x2", String(W - PAD));
      ly.setAttribute("y1", String(gy));
      ly.setAttribute("y2", String(gy));
      ly.setAttribute("stroke", "var(--color-line)");
      ly.setAttribute("stroke-width", "0.75");
      ly.setAttribute("stroke-dasharray", "3 4");
      g.appendChild(ly);
    }

    // Centroid labels for non-noise clusters
    for (const c of data.clusters) {
      if (c.is_noise || !c.centroid) continue;
      const dimmed = state.activeClusterId !== null && state.activeClusterId !== c.cluster_id;
      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("x", String(sx(c.centroid.x)));
      txt.setAttribute("y", String(sy(c.centroid.y) - 12));
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("fill", "var(--color-ink)");
      txt.setAttribute("font-size", "11");
      txt.setAttribute("font-weight", "600");
      txt.setAttribute("opacity", dimmed ? "0.18" : "0.78");
      txt.textContent = c.label;
      g.appendChild(txt);
    }

    // Scatter points
    for (const pt of data.points) {
      const dimmed = state.activeClusterId !== null && state.activeClusterId !== pt.cluster_id;
      const circle = document.createElementNS(ns, "circle");
      circle.setAttribute("cx", String(sx(pt.x)));
      circle.setAttribute("cy", String(sy(pt.y)));
      circle.setAttribute("r", pt.is_noise ? "4.5" : "6.5");
      circle.setAttribute("fill", pt.is_noise ? "transparent" : clusterColor(pt.cluster_id));
      circle.setAttribute("stroke", pt.is_noise ? "var(--color-muted)" : "var(--color-canvas)");
      circle.setAttribute("stroke-width", pt.is_noise ? "1.4" : "1.5");
      if (pt.is_noise) circle.setAttribute("stroke-dasharray", "2 2");
      circle.setAttribute("opacity", dimmed ? "0.15" : "0.92");
      circle.style.cursor = "pointer";

      circle.addEventListener("mouseenter", (ev) => {
        tooltip.innerHTML = `
          <div class="tooltip-cluster">${escapeHtml(pt.cluster_label)}</div>
          <div class="tooltip-title">${escapeHtml(pt.title)}</div>
          ${pt.section_title || pt.filename ? `<div class="tooltip-sub">${escapeHtml([pt.section_title, pt.filename].filter(Boolean).join(" · "))}</div>` : ""}
          ${pt.snippet ? `<div class="tooltip-snippet">${escapeHtml(pt.snippet)}</div>` : ""}
        `;
        tooltip.classList.remove("hidden");
        positionTooltip(ev);
      });
      circle.addEventListener("mousemove", positionTooltip);
      circle.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
      circle.addEventListener("click", (ev) => {
        ev.stopPropagation();
        setActiveCluster(pt.cluster_id);
      });

      g.appendChild(circle);
    }

    svg.appendChild(g);
  }

  function positionTooltip(ev) {
    const frame = $("cluster-svg").parentElement.getBoundingClientRect();
    const tooltip = $("map-tooltip");
    const left = Math.min(ev.clientX - frame.left + 14, frame.width - 320);
    const top = Math.max(10, ev.clientY - frame.top - 10);
    tooltip.style.left = `${Math.max(10, left)}px`;
    tooltip.style.top = `${top}px`;
  }

  function initMapPanZoom() {
    const svg = $("cluster-svg");
    const applyTransform = () => {
      const g = $("cluster-viewport");
      if (g) g.setAttribute("transform", `translate(${state.view.tx}, ${state.view.ty}) scale(${state.view.scale})`);
    };

    svg.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.15 : 0.87;
      state.view.scale = Math.max(0.5, Math.min(6, state.view.scale * factor));
      applyTransform();
    }, { passive: false });

    svg.addEventListener("mousedown", (ev) => {
      state.dragging = true;
      state.dragStart = { x: ev.clientX, y: ev.clientY, tx: state.view.tx, ty: state.view.ty };
    });
    window.addEventListener("mousemove", (ev) => {
      if (!state.dragging) return;
      state.view.tx = state.dragStart.tx + (ev.clientX - state.dragStart.x);
      state.view.ty = state.dragStart.ty + (ev.clientY - state.dragStart.y);
      applyTransform();
    });
    window.addEventListener("mouseup", () => { state.dragging = false; });

    $("zoom-in-btn").addEventListener("click", () => {
      state.view.scale = Math.min(6, state.view.scale * 1.25);
      applyTransform();
    });
    $("zoom-out-btn").addEventListener("click", () => {
      state.view.scale = Math.max(0.5, state.view.scale * 0.8);
      applyTransform();
    });
    $("zoom-reset-btn").addEventListener("click", () => {
      state.view = { scale: 1, tx: 0, ty: 0 };
      applyTransform();
    });
  }

  function renderClusterCards(clusters) {
    const container = $("cluster-cards");
    container.innerHTML = "";
    for (const c of clusters) {
      const card = document.createElement("article");
      card.className = "cluster-card" + (state.activeClusterId === c.cluster_id ? " active" : "");
      const fb = c.feedback || { useful: 0, not_useful: 0 };
      const dotClass = c.is_noise ? "legend-dot noise" : "legend-dot";
      const kwHtml = (c.keywords || []).slice(0, 5).map((k) => `<span class="tag-pill">${escapeHtml(k)}</span>`).join("");
      const samplesHtml = (c.sample_titles || []).slice(0, 3).map((t) => `<li>${escapeHtml(t)}</li>`).join("");

      card.innerHTML = `
        <div>
          <div class="cluster-card-head">
            <div class="cluster-card-title">
              <span class="${dotClass}" style="background:${clusterColor(c.cluster_id)}"></span>
              <span>${escapeHtml(c.label)}</span>
            </div>
            <span class="weight-badge">${Number(c.weight ?? 1.0).toFixed(2)}×</span>
          </div>
          <div class="cluster-stats">${c.point_count} 个片段 · ${c.episode_count} 期节目</div>
          ${kwHtml ? `<div class="tag-row">${kwHtml}</div>` : ""}
          ${samplesHtml ? `<ul class="cluster-samples">${samplesHtml}</ul>` : ""}
        </div>
        <div class="feedback-bar">
          <span class="muted-small">聚类反馈</span>
          <div class="vote-group">
            <button type="button" class="vote-btn useful tap" data-vote="useful">
              有用 <span class="vote-count">${fb.useful}</span>
            </button>
            <button type="button" class="vote-btn not-useful tap" data-vote="not_useful">
              无用 <span class="vote-count">${fb.not_useful}</span>
            </button>
          </div>
        </div>
      `;

      card.addEventListener("click", (ev) => {
        if (ev.target.closest(".vote-btn")) return;
        setActiveCluster(c.cluster_id);
      });

      card.querySelectorAll(".vote-btn").forEach((btn) => {
        btn.addEventListener("click", (ev) => {
          ev.stopPropagation();
          submitFeedback(
            {
              target_type: "cluster",
              target_id: String(c.cluster_id),
              topic_ids: [c.topic_id],
              vote: btn.dataset.vote,
              title: c.label || "",
            },
            btn
          );
        });
      });

      container.appendChild(card);
    }
  }

  // 3. Topic Weights & Recent Feedback
  async function loadWeights() {
    const data = await fetchJson("/api/weights");
    state.weights = data;
    renderWeights(data);
  }

  function renderWeights(data) {
    const p = data.params || { min_weight: 0.4, max_weight: 2.0, base_weight: 1.0 };
    $("weight-formula").textContent =
      `区间 [${p.min_weight}, ${p.max_weight}] · 有用 +${p.useful_step} / 无用 -${p.not_useful_step}`;

    const el = $("weights-list");
    el.innerHTML = "";
    const items = data.items || [];
    if (!items.length) {
      el.innerHTML = `<div class="muted-small">暂无权重记录，点击上方「有用 / 无用」按钮即可生成。</div>`;
      return;
    }

    const span = Math.max(0.01, p.max_weight - p.min_weight);
    for (const it of items) {
      const pct = Math.max(4, Math.min(100, ((it.weight - p.min_weight) / span) * 100));
      const cls = it.weight > p.base_weight + 0.001 ? "boosted" : it.weight < p.base_weight - 0.001 ? "dampened" : "";
      const row = document.createElement("div");
      row.className = "weight-row";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(it.label_zh || it.topic_id)}</strong>
          <div class="muted-small">+${it.useful_count} / -${it.not_useful_count}</div>
        </div>
        <div class="weight-bar-track">
          <div class="weight-bar-fill ${cls}" style="width:${pct.toFixed(1)}%"></div>
        </div>
        <span class="weight-badge">${Number(it.weight).toFixed(2)}×</span>
      `;
      el.appendChild(row);
    }
  }

  async function loadSignals() {
    const data = await fetchJson("/api/feedback?limit=15");
    state.signals = data.signals || [];
    $("stat-signals").textContent = String(data.count || 0);
    renderSignals(state.signals);
  }

  function renderSignals(signals) {
    const el = $("signals-list");
    el.innerHTML = "";
    if (!signals.length) {
      el.innerHTML = `<div class="muted-small">尚无反馈信号。</div>`;
      return;
    }
    for (const s of signals) {
      const row = document.createElement("div");
      row.className = "signal-row";
      const label = s.vote === "useful" ? "有用" : "无用";
      row.innerHTML = `
        <div>
          <strong>${escapeHtml(s.title || s.topic_id || s.target_id)}</strong>
          <div class="muted-small">${escapeHtml(s.target_type)} · ${escapeHtml(s.topic_id)} · ${escapeHtml((s.created_at || "").slice(0, 16).replace("T", " "))}</div>
        </div>
        <span class="signal-badge ${escapeHtml(s.vote)}">${label}</span>
      `;
      el.appendChild(row);
    }
  }

  async function init() {
    initTheme();
    initMapPanZoom();
    $("refresh-digest-btn").addEventListener("click", () => {
      loadDigest($("digest-date-input").value || null);
    });
    $("digest-date-input").addEventListener("change", (ev) => {
      loadDigest(ev.target.value || null);
    });

    await Promise.all([loadDigest(), loadClusters(), loadWeights(), loadSignals()]);
  }

  document.addEventListener("DOMContentLoaded", init);
})();
