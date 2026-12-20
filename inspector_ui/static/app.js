// Inspector WebUI Frontend SPA (No-build ES Module)

const state = {
  projects: [],
  currentProjectId: null,
  tasks: [],
  currentTaskKey: "braid",
  assets: [],
  totalAssets: 0,
  page: 0,
  pageSize: 120,
  currentAssetIndex: -1,
  currentAsset: null,
  selectedRevIds: new Set(),
  compareMode: "orig_vs_latest",
  overlayLayer: "none",
  templates: [],
  comfyModels: { connected: false, ckpts: [], loras: [] },
  activeJobId: null,
  pollTimer: null,
};

const TASK_PRESETS = {
  armband: { label: "armband (腕飾り)", work_size: 768, context_mult: 2.8, erase_denoise: 0.8, add_denoise: 0.65, lora_strength: 0.9 },
  pouch: { label: "pouch (ベルトポーチ)", work_size: 768, context_mult: 2.6, erase_denoise: 0.8, add_denoise: 0.65, lora_strength: 0.9 },
  hair_ornament: { label: "hair_ornament (髪飾り全般)", work_size: 768, context_mult: 3.2, erase_denoise: 0.82, add_denoise: 0.6, lora_strength: 0.95 },
  face_detail: { label: "face_detail (顔・耳ディテール)", work_size: 768, context_mult: 2.5, erase_denoise: 0.72, add_denoise: 0.55, lora_strength: 0.85 },
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 3000) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), ms);
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) return res.json();
  return res;
}

function fileUrl(relPath, thumb = null) {
  if (!relPath) return "";
  const encoded = relPath.split("/").map(encodeURIComponent).join("/");
  const q = thumb ? `?thumb=${thumb}&t=${Date.now()}` : `?t=${Date.now()}`;
  return `/files/${encoded}${q}`;
}

function fileUrlStable(relPath, thumb = null) {
  if (!relPath) return "";
  const encoded = relPath.split("/").map(encodeURIComponent).join("/");
  return thumb ? `/files/${encoded}?thumb=${thumb}` : `/files/${encoded}`;
}

function currentTaskObj() {
  return state.tasks.find((t) => t.task_key === state.currentTaskKey) || state.tasks[0] || null;
}

// --- Projects, Tasks & Monitor Bar ---

async function loadProjects(selectId = null, selectTaskKey = null) {
  const data = await api("/api/projects");
  state.projects = data.projects || [];
  const sel = $("projectSelect");
  sel.innerHTML = "";
  if (state.projects.length === 0) {
    sel.innerHTML = `<option value="">(スナップショットなし)</option>`;
    $("taskSelect").innerHTML = `<option value="">-</option>`;
    state.currentProjectId = null;
    state.tasks = [];
    updateMonitorBar(null);
    renderGrid([]);
    return;
  }
  for (const p of state.projects) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = `${p.name} (${p.stats.total}枚)`;
    sel.appendChild(opt);
  }
  const targetId = selectId || state.currentProjectId || state.projects[0].id;
  state.currentProjectId = Number(targetId);
  sel.value = String(state.currentProjectId);

  const currentProj = state.projects.find((p) => p.id === state.currentProjectId);
  renderTaskSelect(currentProj, selectTaskKey);
  syncTaskDefaultsToBatchUI();
  await loadAssets();
}

function renderTaskSelect(proj, selectTaskKey = null) {
  state.tasks = proj?.tasks || [];
  const tsel = $("taskSelect");
  tsel.innerHTML = "";
  if (!state.tasks.length) {
    tsel.innerHTML = `<option value="braid">braid (髪飾り)</option>`;
    state.currentTaskKey = "braid";
    updateMonitorBar(proj?.stats);
    return;
  }
  for (const t of state.tasks) {
    const opt = document.createElement("option");
    opt.value = t.task_key;
    opt.textContent = t.label || t.task_key;
    tsel.appendChild(opt);
  }
  const desired = selectTaskKey || state.currentTaskKey;
  if (state.tasks.some((t) => t.task_key === desired)) {
    state.currentTaskKey = desired;
  } else {
    state.currentTaskKey = state.tasks[0].task_key;
  }
  tsel.value = state.currentTaskKey;
  const activeTask = currentTaskObj();
  updateMonitorBar(activeTask?.stats || proj?.stats);
}

function updateMonitorBar(stats) {
  const s = stats?.by_status || {};
  $("cntAll").textContent = stats?.total ?? 0;
  $("cntAuto").textContent = s.auto_adopted ?? 0;
  $("cntPending").textContent = s.pending ?? 0;
  $("cntAdopt").textContent = s.adopt ?? 0;
  $("cntReErase").textContent = s.re_erase ?? 0;
  $("cntReAdd").textContent = s.re_add ?? 0;
  $("cntManual").textContent = s.manual_needed ?? 0;
  $("cntNg").textContent = s.ng ?? 0;
}

async function refreshProjectStats() {
  if (!state.currentProjectId) return;
  const proj = await api(`/api/projects/${state.currentProjectId}?task_key=${encodeURIComponent(state.currentTaskKey)}`);
  state.tasks = proj.tasks || [];
  updateMonitorBar(proj.stats);
}

function syncTaskDefaultsToBatchUI() {
  const t = currentTaskObj();
  if (!t) return;
  const cfg = t.config || {};
  if (cfg.work_size !== undefined) $("inpWorkSize").value = cfg.work_size;
  if (cfg.context_mult !== undefined) $("inpContextMult").value = cfg.context_mult;
  if (cfg.lora_strength !== undefined) $("inpLoraStr").value = cfg.lora_strength;
  if ($("selTemplate").value === t.erase_template && cfg.erase_denoise !== undefined) {
    $("inpDenoise").value = cfg.erase_denoise;
  } else if ($("selTemplate").value === t.add_template && cfg.add_denoise !== undefined) {
    $("inpDenoise").value = cfg.add_denoise;
  }
}

// --- Assets Grid, Filters & Pagination ---

async function loadAssets(resetPage = false) {
  if (resetPage) state.page = 0;
  if (!state.currentProjectId) {
    renderGrid([]);
    return;
  }
  const q = new URLSearchParams();
  q.set("task_key", state.currentTaskKey);
  const status = $("fltStatus").value;
  if (status && status !== "all") q.set("status", status);
  if ($("chkRepairOnly").checked && status !== "auto_adopted") {
    q.set("repair_only", "true");
  }
  const facing = $("fltFacing").value;
  if (facing && facing !== "all") q.set("facing", facing);
  const framing = $("fltFraming").value;
  if (framing && framing !== "all") q.set("framing", framing);
  const cam = $("fltCamera").value;
  if (cam && cam !== "all") q.set("camera_angle", cam);
  const minR = $("fltRound").value;
  if (minR) q.set("min_round", minR);
  if ($("chkManualOnly").checked) q.set("has_manual_edit", "true");
  const search = $("inpSearch").value.trim();
  if (search) q.set("search", search);
  q.set("limit", String(state.pageSize));
  q.set("offset", String(state.page * state.pageSize));

  const data = await api(`/api/projects/${state.currentProjectId}/assets?${q.toString()}`);
  state.assets = data.items || [];
  state.totalAssets = Number(data.total || 0);
  populateFacets(data.facets || {});
  renderGrid(state.assets);
  renderPagination();
}

function renderPagination() {
  const bar = $("paginationBar");
  if (state.totalAssets === 0) {
    bar.classList.add("hidden");
    return;
  }
  bar.classList.remove("hidden");
  const totalPages = Math.max(1, Math.ceil(state.totalAssets / state.pageSize));
  const start = state.page * state.pageSize + 1;
  const end = Math.min(state.totalAssets, (state.page + 1) * state.pageSize);
  $("pageInfoLabel").textContent = `全 ${state.totalAssets} 件中 ${start}〜${end} 件（ページ ${state.page + 1} / ${totalPages}）`;
  $("btnPagePrev").disabled = state.page <= 0;
  $("btnPageNext").disabled = state.page + 1 >= totalPages;
}

function populateFacets(facets) {
  const fill = (id, label, values) => {
    const sel = $(id);
    const prev = sel.value;
    sel.innerHTML = `<option value="all">${label}: すべて</option>`;
    for (const v of values || []) {
      const opt = document.createElement("option");
      opt.value = v;
      opt.textContent = v;
      sel.appendChild(opt);
    }
    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
  };
  fill("fltFacing", "向き (facing)", facets.facing);
  fill("fltFraming", "構図 (framing)", facets.framing);
  fill("fltCamera", "アングル", facets.camera_angle);
}

function renderGrid(items) {
  const grid = $("assetGrid");
  const empty = $("emptyState");
  grid.innerHTML = "";
  if (!items.length) {
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");

  items.forEach((a, idx) => {
    const card = document.createElement("div");
    card.className = "asset-card";
    card.innerHTML = `
      <img class="asset-thumb" loading="lazy" src="${fileUrlStable(a.current_rel_path || a.orig_rel_path, 360)}" alt="${a.orig_file_name}" />
      <div class="asset-card-body">
        <div class="asset-card-title" title="${a.orig_file_name}">#${a.id} ${a.orig_file_name}</div>
        <div class="asset-card-meta">
          <span class="badge status-${a.status}">${a.status}</span>
          <span class="badge">${a.facing}</span>
          <span class="badge">${a.framing}</span>
          ${a.round_count > 0 ? `<span class="badge">R${a.round_count}</span>` : ""}
          ${a.has_manual_edit ? `<span class="badge">手動済</span>` : ""}
        </div>
      </div>
    `;
    card.addEventListener("click", () => openDetailAt(idx));
    grid.appendChild(card);
  });
}

// --- Detail Compare View ---

async function openDetailAt(index) {
  if (index < 0 || index >= state.assets.length) return;
  state.currentAssetIndex = index;
  state.selectedRevIds.clear();
  const brief = state.assets[index];
  state.currentAsset = await api(`/api/assets/${brief.id}?task_key=${encodeURIComponent(state.currentTaskKey)}`);
  $("gridView").classList.add("hidden");
  $("detailView").classList.remove("hidden");
  renderDetail();
}

function closeDetail() {
  $("detailView").classList.add("hidden");
  $("gridView").classList.remove("hidden");
  loadProjects(state.currentProjectId, state.currentTaskKey);
}

function renderDetail() {
  const a = state.currentAsset;
  if (!a) return;
  const tObj = currentTaskObj();

  // Prune any selected rev IDs that no longer exist
  const validIds = new Set((a.revisions || []).filter((r) => r.stage !== "orig").map((r) => r.id));
  for (const id of [...state.selectedRevIds]) {
    if (!validIds.has(id)) state.selectedRevIds.delete(id);
  }

  $("detFileName").textContent = `#${a.id} ${a.orig_file_name}`;
  $("detIndexLabel").textContent = `${state.currentAssetIndex + 1} / ${state.assets.length}`;
  $("detMetaBadges").innerHTML = `
    <span class="badge status-re_add">部位: ${tObj?.label || state.currentTaskKey}</span>
    <span class="badge status-${a.status}">${a.status}</span>
    <span class="badge">${a.audit_bucket}</span>
    <span class="badge">${a.facing} / ${a.framing}</span>
    <span class="badge">Round ${a.round_count}</span>
  `;

  $("inpDetFacing").value = a.facing || "";
  $("inpDetFraming").value = a.framing || "";
  $("inpDetCamera").value = a.camera_angle || "";
  $("inpDetNote").value = a.note || "";
  $("psdUploadFeedback").classList.add("hidden");

  document.querySelectorAll(".btn-decision").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.decision === a.status);
  });

  renderCompareStage();
  renderTimeline();
  updateRevDeleteToolbar();
}

function updateRevDeleteToolbar() {
  const cnt = state.selectedRevIds.size;
  const btn = $("btnDeleteSelectedRevs");
  if (!btn) return;
  btn.textContent = `選択を削除 (${cnt})`;
  btn.disabled = cnt === 0;
}

function makeRevCheckOverlay(revId) {
  const label = document.createElement("label");
  label.className = "rev-check-label";
  label.title = "削除対象として選択";
  label.addEventListener("click", (e) => e.stopPropagation());
  const chk = document.createElement("input");
  chk.type = "checkbox";
  chk.checked = state.selectedRevIds.has(revId);
  chk.addEventListener("change", (e) => {
    e.stopPropagation();
    if (chk.checked) state.selectedRevIds.add(revId);
    else state.selectedRevIds.delete(revId);
    renderCompareStage();
    renderTimeline();
    updateRevDeleteToolbar();
  });
  label.appendChild(chk);
  return label;
}

async function deleteSelectedRevisions() {
  const a = state.currentAsset;
  const ids = [...state.selectedRevIds];
  if (!a || !ids.length) return;
  const includesCurrent = ids.includes(a.current_rev_id);
  const msg =
    `選択した ${ids.length} 件の生成結果（リビジョン）を削除しますか？\n` +
    `※ 元画像 (orig) は保護されます。` +
    (includesCurrent ? "\n※ 現在採用中のリビジョンが含まれています（削除後は残っている最新リビジョンに自動で切り替わります）。" : "");
  if (!window.confirm(msg)) return;

  try {
    const res = await api(`/api/assets/${a.id}/revisions/delete`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ revision_ids: ids, task_key: state.currentTaskKey }),
    });
    state.selectedRevIds.clear();
    state.currentAsset = res.asset;
    showToast(`${res.deleted_ids.length} 件の生成結果を削除しました`);
    renderDetail();
  } catch (err) {
    showToast(`削除失敗: ${err.message}`, 4500);
  }
}

function renderCompareStage() {
  const a = state.currentAsset;
  if (!a) return;
  const revs = a.revisions || [];
  const origRel = a.orig_rel_path;
  const latestRel = a.current_rel_path || origRel;
  const pass1Rel = a.pass1_rel_path || origRel;
  const round1Rev = revs.find((r) => r.round_no === 1 && (r.stage === "pass2" || r.stage === "re_add")) || revs[0];

  const twoPane = $("twoPaneCompare");
  const multiGrid = $("multiSeedCompare");

  if (state.compareMode === "multi_seed") {
    twoPane.classList.add("hidden");
    multiGrid.classList.remove("hidden");
    multiGrid.innerHTML = "";
    const candidates = revs.filter((r) => r.stage !== "orig");
    if (!candidates.length) {
      multiGrid.innerHTML = `<div class="empty-state">生成リビジョンがまだありません。</div>`;
    } else {
      for (const r of candidates) {
        const card = document.createElement("div");
        const isChecked = state.selectedRevIds.has(r.id);
        card.className = `seed-card ${r.id === a.current_rev_id ? "selected" : ""} ${isChecked ? "checked-delete" : ""}`;
        card.innerHTML = `
          <img src="${fileUrl(r.rel_path)}" alt="${r.stage}" />
          <div class="seed-card-foot">
            <strong>[${r.task_key || "braid"}] R${r.round_no} ${r.stage}</strong>
            <span>seed: ${r.seed ?? "-"} ${r.id === a.current_rev_id ? "★採用中" : ""}</span>
          </div>
        `;
        card.appendChild(makeRevCheckOverlay(r.id));
        card.addEventListener("click", () => selectRevision(r.id));
        multiGrid.appendChild(card);
      }
    }
    return;
  }

  multiGrid.classList.add("hidden");
  twoPane.classList.remove("hidden");

  if (state.compareMode === "orig_vs_latest") {
    $("leftPaneLabel").textContent = "元画像 (orig)";
    $("rightPaneLabel").textContent = `最新 (${a.current_stage})`;
    $("imgLeft").src = fileUrl(origRel);
    $("imgRight").src = fileUrl(latestRel);
  } else if (state.compareMode === "pass1_vs_latest") {
    $("leftPaneLabel").textContent = `Pass 1 [${state.currentTaskKey}]`;
    $("rightPaneLabel").textContent = `最新 (${a.current_stage})`;
    $("imgLeft").src = fileUrl(pass1Rel);
    $("imgRight").src = fileUrl(latestRel);
  } else if (state.compareMode === "round1_vs_latest") {
    $("leftPaneLabel").textContent = `Round 1 (${round1Rev?.stage || "orig"})`;
    $("rightPaneLabel").textContent = `最新 (R${a.round_count} ${a.current_stage})`;
    $("imgLeft").src = fileUrl(round1Rev?.rel_path || origRel);
    $("imgRight").src = fileUrl(latestRel);
  }

  updateOverlayImage();
}

function updateOverlayImage() {
  const a = state.currentAsset;
  const ov = $("imgOverlay");
  const opacity = Number($("rngOverlayOpacity").value);
  if (!a || state.overlayLayer === "none") {
    ov.classList.add("hidden");
    return;
  }
  const layerInfo = a.active_layers?.[state.overlayLayer];
  if (!layerInfo) {
    ov.classList.add("hidden");
    showToast(`部位 '${state.currentTaskKey}' のレイヤー '${state.overlayLayer}' はまだ未登録です`);
    return;
  }
  ov.src = fileUrl(layerInfo.rel_path);
  ov.style.opacity = String(opacity);
  ov.classList.remove("hidden");
}

function renderTimeline() {
  const a = state.currentAsset;
  const strip = $("revisionTimeline");
  strip.innerHTML = "";
  for (const r of a.revisions || []) {
    const div = document.createElement("div");
    const isChecked = state.selectedRevIds.has(r.id);
    div.className = `rev-item ${r.id === a.current_rev_id ? "current" : ""} ${isChecked ? "checked-delete" : ""}`;
    div.innerHTML = `
      <img src="${fileUrlStable(r.rel_path, 200)}" alt="${r.stage}" />
      <div class="rev-item-label">${r.task_key ? `[${r.task_key}] ` : ""}R${r.round_no} ${r.stage}${r.seed ? ` s:${String(r.seed).slice(-4)}` : ""}</div>
    `;
    if (r.stage !== "orig") {
      div.appendChild(makeRevCheckOverlay(r.id));
    }
    div.addEventListener("click", () => selectRevision(r.id));
    strip.appendChild(div);
  }
}

async function selectRevision(revId) {
  const a = state.currentAsset;
  if (!a) return;
  state.currentAsset = await api(`/api/assets/${a.id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task_key: state.currentTaskKey, current_rev_id: revId }),
  });
  showToast(`リビジョン #${revId} に切り替えました`);
  renderDetail();
}

async function applyDecision(decision) {
  const a = state.currentAsset;
  if (!a) return;
  state.currentAsset = await api(`/api/assets/${a.id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ task_key: state.currentTaskKey, status: decision }),
  });
  state.assets[state.currentAssetIndex].status = decision;
  showToast(`[${state.currentTaskKey}] #${a.id} → ${decision} に保存しました`);
  await refreshProjectStats();

  if ($("chkAutoNext").checked && state.currentAssetIndex + 1 < state.assets.length) {
    await openDetailAt(state.currentAssetIndex + 1);
  } else {
    renderDetail();
  }
}

// --- PSD Download / Upload / Single PNG Fallback ---

function downloadCurrentPsd() {
  if (!state.currentAsset) return;
  window.location.href = `/api/assets/${state.currentAsset.id}/psd?task_key=${encodeURIComponent(state.currentTaskKey)}`;
}

async function uploadPsdFile(file) {
  if (!state.currentAsset || !file) return;
  const fd = new FormData();
  fd.append("file", file);
  const fb = $("psdUploadFeedback");
  fb.textContent = "PSD を解析・自動分解中...";
  fb.classList.remove("hidden");
  try {
    const res = await api(
      `/api/assets/${state.currentAsset.id}/psd?task_key=${encodeURIComponent(state.currentTaskKey)}`,
      { method: "POST", body: fd },
    );
    state.currentAsset = res.asset;
    const updNames = (res.updated_layers || []).map((l) => `${l.layer_type} (v${l.version_no})`);
    if (res.manual_revision) updNames.push(`manual_edit (rev#${res.manual_revision.id})`);
    fb.textContent = updNames.length
      ? `[${state.currentTaskKey}] 取り込み完了:\n更新: ${updNames.join(", ")}`
      : "変更のあるレイヤーは検出されませんでした（レイヤー名を確認してください）。";
    renderDetail();
    showToast("PSD を取り込みました");
  } catch (err) {
    fb.textContent = `エラー: ${err.message}`;
  }
}

async function uploadSingleLayerPng(layerType, file) {
  if (!state.currentAsset || !file) return;
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await api(
      `/api/assets/${state.currentAsset.id}/layers/${layerType}?task_key=${encodeURIComponent(state.currentTaskKey)}`,
      { method: "POST", body: fd },
    );
    state.currentAsset = res.asset;
    showToast(`[${state.currentTaskKey}] ${layerType} を PNG から更新しました`);
    renderDetail();
  } catch (err) {
    showToast(`アップロード失敗: ${err.message}`, 4500);
  }
}

// --- Task Settings / Add Modal ---

function populateTaskTemplateDropdowns() {
  for (const id of ["edtTaskEraseTpl", "edtTaskAddTpl", "newTaskEraseTpl", "newTaskAddTpl"]) {
    const sel = $(id);
    if (!sel) continue;
    sel.innerHTML = "";
    for (const t of state.templates) {
      const opt = document.createElement("option");
      opt.value = t.name;
      opt.textContent = t.label || t.name;
      sel.appendChild(opt);
    }
  }
}

function openTaskModal() {
  if (!state.currentProjectId) return showToast("先にスナップショットを選択してください");
  populateTaskTemplateDropdowns();
  const t = currentTaskObj();
  if (t) {
    const cfg = t.config || {};
    $("edtTaskKey").value = t.task_key;
    $("edtTaskLabel").value = t.label || t.task_key;
    $("edtTaskEraseTpl").value = t.erase_template || "braid_re_erase";
    $("edtTaskAddTpl").value = t.add_template || "braid_re_add";
    $("edtTaskWorkSize").value = cfg.work_size ?? 768;
    $("edtTaskContextMult").value = cfg.context_mult ?? 3.2;
    $("edtTaskLoraStr").value = cfg.lora_strength ?? 0.95;
    $("edtTaskEraseDenoise").value = cfg.erase_denoise ?? 0.82;
    $("edtTaskAddDenoise").value = cfg.add_denoise ?? 0.6;
  }
  $("newTaskEraseTpl").value = state.templates.find((x) => x.stage_type === "re_erase")?.name || state.templates[0]?.name || "";
  $("newTaskAddTpl").value = state.templates.find((x) => x.stage_type === "re_add")?.name || state.templates[0]?.name || "";
  $("taskFeedback").classList.add("hidden");
  $("modalTask").classList.remove("hidden");
}

// --- ComfyUI Templates, Config & Jobs ---

async function loadComfyAndTemplates() {
  const [tplRes, cfgRes, prepDef] = await Promise.all([
    api("/api/templates"),
    api("/api/comfy/config"),
    api("/api/prep/defaults"),
  ]);
  state.templates = tplRes.templates || [];
  $("inpComfyUrl").value = cfgRes.comfy_url || "http://127.0.0.1:8188";
  if (prepDef?.erase_yolo_weights) $("inpPrepYoloWeights").value = prepDef.erase_yolo_weights;
  if (prepDef?.side) $("selPrepSide").value = prepDef.side;

  const sel = $("selTemplate");
  sel.innerHTML = "";
  for (const t of state.templates) {
    const opt = document.createElement("option");
    opt.value = t.name;
    opt.textContent = t.label || t.name;
    sel.appendChild(opt);
  }
  applyTemplateDefaults();
  await refreshComfyModels();
}

function applyTemplateDefaults() {
  const name = $("selTemplate").value;
  const tpl = state.templates.find((t) => t.name === name);
  if (!tpl) return;
  const d = tpl.defaults || {};
  const cs = tpl.crop_stitch || {};
  if (d.denoise !== undefined) $("inpDenoise").value = d.denoise;
  if (d.lora_strength !== undefined) $("inpLoraStr").value = d.lora_strength;
  if (d.num_seeds !== undefined) $("inpNumSeeds").value = d.num_seeds;
  if (d.seed !== undefined) $("inpSeeds").value = d.seed;
  if (cs.work_size !== undefined) $("inpWorkSize").value = cs.work_size;
  if (cs.context_mult !== undefined) $("inpContextMult").value = cs.context_mult;
  if (tpl.stage_type) $("selTargetStatus").value = tpl.stage_type;
  syncTaskDefaultsToBatchUI();
}

async function refreshComfyModels() {
  const res = await api("/api/comfy/models");
  state.comfyModels = res;
  const pill = $("comfyStatusPill");
  if (res.connected) {
    pill.textContent = `ComfyUI: 接続OK`;
    pill.classList.remove("offline");
    pill.classList.add("online");
    $("comfyConnMsg").textContent = `接続OK: ${res.comfy_url} (Checkpoints: ${res.ckpts.length}, LoRAs: ${res.loras.length})`;
  } else {
    pill.textContent = `ComfyUI: 未接続`;
    pill.classList.remove("online");
    pill.classList.add("offline");
    $("comfyConnMsg").textContent = `未接続 (${res.comfy_url}): ${res.error}`;
  }

  const fillSelect = (id, list) => {
    const sel = $(id);
    sel.innerHTML = `<option value="">(テンプレート既定値を使用)</option>`;
    for (const item of list || []) {
      const opt = document.createElement("option");
      opt.value = item;
      opt.textContent = item;
      sel.appendChild(opt);
    }
  };
  fillSelect("selCkpt", res.ckpts);
  fillSelect("selLora", res.loras);
}

function collectBatchParams() {
  const rawSeeds = $("inpSeeds").value.trim();
  const params = {
    denoise: Number($("inpDenoise").value),
    lora_strength: Number($("inpLoraStr").value),
    num_seeds: Number($("inpNumSeeds").value),
    work_size: Number($("inpWorkSize").value),
    context_mult: Number($("inpContextMult").value),
    extra_positive: $("inpExtraPos").value.trim(),
    extra_negative: $("inpExtraNeg").value.trim(),
    auto_prep_if_missing: $("chkAutoPrepMissing")?.checked ?? true,
    side: $("selPrepSide")?.value || "right",
    erase_yolo_weights: $("inpPrepYoloWeights")?.value.trim() || "",
  };
  if ($("selCkpt").value) params.ckpt_name = $("selCkpt").value;
  if ($("selLora").value) params.lora_name = $("selLora").value;
  if (rawSeeds.includes(",")) {
    params.seeds = rawSeeds.split(",").map((s) => Number(s.trim())).filter((n) => !Number.isNaN(n));
  } else if (rawSeeds) {
    params.seed = Number(rawSeeds);
  }
  return params;
}

async function submitPrepJob({ assetIds = null, targetStatuses = null, overwrite = false }) {
  if (!state.currentProjectId) return;
  const body = {
    project_id: state.currentProjectId,
    task_key: state.currentTaskKey,
    asset_ids: assetIds,
    target_statuses: targetStatuses,
    overwrite,
    params: {
      side: $("selPrepSide")?.value || "right",
      erase_yolo_weights: $("inpPrepYoloWeights")?.value.trim() || "",
    },
  };
  const job = await api("/api/jobs/prep", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  showToast(`[${state.currentTaskKey}] マスク自動生成ジョブ #${job.id} を開始しました (${job.total} 枚)`);
  startPollingJob(job.id);
}

async function submitComfyJob({ templateName, assetIds = null, targetStatus = null }) {
  if (!state.currentProjectId) return;
  const body = {
    project_id: state.currentProjectId,
    task_key: state.currentTaskKey,
    template_name: templateName,
    asset_ids: assetIds,
    target_status: targetStatus,
    params: collectBatchParams(),
  };
  const job = await api("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  showToast(`[${state.currentTaskKey}] ジョブ #${job.id} を開始しました (${job.total} ステップ)`);
  startPollingJob(job.id);
}

function startPollingJob(jobId) {
  state.activeJobId = jobId;
  $("jobBanner").classList.remove("hidden");
  clearInterval(state.pollTimer);
  const poll = async () => {
    try {
      const job = await api(`/api/jobs/${jobId}`);
      $("jobBannerText").textContent = `ジョブ #${job.id} [${job.task_key || state.currentTaskKey}] (${job.template_name}): ${job.message || job.status}`;
      $("jobBannerProgress").textContent = `${job.progress} / ${job.total}`;
      const pct = job.total > 0 ? Math.min(100, Math.round((job.progress / job.total) * 100)) : 0;
      $("jobProgressFill").style.width = `${pct}%`;
      if (["completed", "completed_with_errors", "failed"].includes(job.status)) {
        clearInterval(state.pollTimer);
        showToast(`ジョブ #${job.id} 終了: ${job.message}`, 4500);
        setTimeout(() => $("jobBanner").classList.add("hidden"), 5000);
        if (job.job_type === "psd_bulk_zip" && job.status === "completed") {
          window.location.href = `/api/jobs/${job.id}/download`;
          return;
        }
        await loadProjects(state.currentProjectId, state.currentTaskKey);
        if (state.currentAsset && !$("detailView").classList.contains("hidden")) {
          state.currentAsset = await api(`/api/assets/${state.currentAsset.id}?task_key=${encodeURIComponent(state.currentTaskKey)}`);
          renderDetail();
        }
      }
    } catch (_) {
      clearInterval(state.pollTimer);
    }
  };
  poll();
  state.pollTimer = setInterval(poll, 1200);
}

// --- Event Bindings ---

function bindEvents() {
  $("projectSelect").addEventListener("change", (e) => {
    state.currentProjectId = Number(e.target.value);
    state.page = 0;
    const proj = state.projects.find((p) => p.id === state.currentProjectId);
    renderTaskSelect(proj);
    syncTaskDefaultsToBatchUI();
    loadAssets(true);
  });

  $("taskSelect").addEventListener("change", async (e) => {
    state.currentTaskKey = e.target.value;
    state.page = 0;
    const activeTask = currentTaskObj();
    updateMonitorBar(activeTask?.stats);
    syncTaskDefaultsToBatchUI();
    showToast(`対象部位を '${activeTask?.label || state.currentTaskKey}' に切り替えました`);
    if (!$("detailView").classList.contains("hidden") && state.currentAsset) {
      state.currentAsset = await api(`/api/assets/${state.currentAsset.id}?task_key=${encodeURIComponent(state.currentTaskKey)}`);
      renderDetail();
    } else {
      await loadAssets(true);
    }
  });

  // Task settings modal
  $("btnOpenTaskModal").addEventListener("click", openTaskModal);
  document.querySelectorAll("[data-task-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-task-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $("taskTabEdit").classList.toggle("hidden", btn.dataset.taskTab !== "edit");
      $("taskTabNew").classList.toggle("hidden", btn.dataset.taskTab !== "new");
    });
  });

  $("selNewTaskPreset").addEventListener("change", (e) => {
    const key = e.target.value;
    if (!key) return;
    const preset = TASK_PRESETS[key];
    $("newTaskKey").value = key;
    $("newTaskLabel").value = preset?.label || key;
  });

  $("btnSaveTaskConfig").addEventListener("click", async () => {
    const fb = $("taskFeedback");
    try {
      await api(`/api/projects/${state.currentProjectId}/tasks/${encodeURIComponent(state.currentTaskKey)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          label: $("edtTaskLabel").value.trim(),
          erase_template: $("edtTaskEraseTpl").value,
          add_template: $("edtTaskAddTpl").value,
          config: {
            work_size: Number($("edtTaskWorkSize").value),
            context_mult: Number($("edtTaskContextMult").value),
            lora_strength: Number($("edtTaskLoraStr").value),
            erase_denoise: Number($("edtTaskEraseDenoise").value),
            add_denoise: Number($("edtTaskAddDenoise").value),
          },
        }),
      });
      fb.textContent = "部位設定を保存しました。";
      fb.classList.remove("hidden");
      await loadProjects(state.currentProjectId, state.currentTaskKey);
    } catch (err) {
      fb.textContent = `エラー: ${err.message}`;
      fb.classList.remove("hidden");
    }
  });

  $("btnCreateTask").addEventListener("click", async () => {
    const tkey = $("newTaskKey").value.trim();
    if (!tkey) return showToast("部位キーを入力してください");
    const preset = TASK_PRESETS[tkey] || {};
    const fb = $("taskFeedback");
    try {
      const created = await api(`/api/projects/${state.currentProjectId}/tasks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_key: tkey,
          label: $("newTaskLabel").value.trim() || tkey,
          erase_template: $("newTaskEraseTpl").value,
          add_template: $("newTaskAddTpl").value,
          initial_status_mode: $("selNewTaskInitMode").value,
          config: {
            work_size: preset.work_size ?? 768,
            context_mult: preset.context_mult ?? 3.0,
            erase_denoise: preset.erase_denoise ?? 0.8,
            add_denoise: preset.add_denoise ?? 0.65,
            lora_strength: preset.lora_strength ?? 0.9,
          },
        }),
      });
      $("modalTask").classList.add("hidden");
      showToast(`新規部位タスク '${created.label}' を作成しました`);
      await loadProjects(state.currentProjectId, created.task_key);
    } catch (err) {
      fb.textContent = `エラー: ${err.message}`;
      fb.classList.remove("hidden");
    }
  });

  // Monitor bar click -> quick status filter
  document.querySelectorAll(".stat-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const st = chip.dataset.status;
      $("fltStatus").value = st;
      if (st === "auto_adopted" || st === "all") {
        $("chkRepairOnly").checked = false;
      }
      document.querySelectorAll(".stat-chip").forEach((c) => c.classList.remove("active"));
      chip.classList.add("active");
      loadAssets(true);
    });
  });

  for (const id of ["chkRepairOnly", "fltStatus", "fltFacing", "fltFraming", "fltCamera", "fltRound", "chkManualOnly"]) {
    $(id).addEventListener("change", () => loadAssets(true));
  }
  $("inpSearch").addEventListener("input", () => {
    clearTimeout(bindEvents._st);
    bindEvents._st = setTimeout(() => loadAssets(true), 250);
  });
  $("btnRefresh").addEventListener("click", () => loadProjects(state.currentProjectId, state.currentTaskKey));

  // Pagination
  $("btnPagePrev").addEventListener("click", () => {
    if (state.page > 0) {
      state.page -= 1;
      loadAssets(false);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });
  $("btnPageNext").addEventListener("click", () => {
    const totalPages = Math.max(1, Math.ceil(state.totalAssets / state.pageSize));
    if (state.page + 1 < totalPages) {
      state.page += 1;
      loadAssets(false);
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });
  $("selPageSize").addEventListener("change", (e) => {
    state.pageSize = Number(e.target.value) || 120;
    loadAssets(true);
  });

  // Detail nav & decisions
  $("btnBackToGrid").addEventListener("click", closeDetail);
  $("btnPrevAsset").addEventListener("click", () => openDetailAt(state.currentAssetIndex - 1));
  $("btnNextAsset").addEventListener("click", () => openDetailAt(state.currentAssetIndex + 1));

  // Revision selection & deletion
  $("btnSelectNonCurrentRevs").addEventListener("click", () => {
    const a = state.currentAsset;
    if (!a) return;
    state.selectedRevIds.clear();
    for (const r of a.revisions || []) {
      if (r.stage !== "orig" && r.id !== a.current_rev_id) {
        state.selectedRevIds.add(r.id);
      }
    }
    renderCompareStage();
    renderTimeline();
    updateRevDeleteToolbar();
  });
  $("btnClearRevSelection").addEventListener("click", () => {
    state.selectedRevIds.clear();
    renderCompareStage();
    renderTimeline();
    updateRevDeleteToolbar();
  });
  $("btnDeleteSelectedRevs").addEventListener("click", deleteSelectedRevisions);

  document.querySelectorAll(".btn-decision").forEach((btn) => {
    btn.addEventListener("click", () => applyDecision(btn.dataset.decision));
  });

  // Compare modes & overlays
  document.querySelectorAll("#compareModeGroup .btn-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.compareMode = btn.dataset.mode;
      document.querySelectorAll("#compareModeGroup .btn-tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderCompareStage();
    });
  });

  document.querySelectorAll(".overlay-controls .btn-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.overlayLayer = btn.dataset.overlay;
      document.querySelectorAll(".overlay-controls .btn-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      updateOverlayImage();
    });
  });
  $("rngOverlayOpacity").addEventListener("input", updateOverlayImage);

  // PSD round-trip
  $("btnDownloadPsd").addEventListener("click", downloadCurrentPsd);
  const dz = $("psdDropZone");
  dz.addEventListener("click", () => $("inpPsdFile").click());
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    const file = e.dataTransfer.files?.[0];
    if (file) uploadPsdFile(file);
  });
  $("inpPsdFile").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) uploadPsdFile(file);
    e.target.value = "";
  });

  // Single PNG fallback
  document.querySelectorAll(".png-slot input[type=file]").forEach((inp) => {
    inp.addEventListener("change", (e) => {
      const f = e.target.files?.[0];
      if (f) uploadSingleLayerPng(inp.dataset.layer, f);
      e.target.value = "";
    });
  });

  // Single-asset prep & ComfyUI execution (uses current task's configured templates)
  $("btnSinglePrep").addEventListener("click", () => {
    if (!state.currentAsset) return;
    submitPrepJob({ assetIds: [state.currentAsset.id], overwrite: false });
  });
  $("btnSingleReErase").addEventListener("click", () => {
    if (!state.currentAsset) return;
    const t = currentTaskObj();
    const tpl = t?.erase_template || state.templates.find((x) => x.stage_type === "re_erase")?.name || "braid_re_erase";
    submitComfyJob({ templateName: tpl, assetIds: [state.currentAsset.id] });
  });
  $("btnSingleReAdd").addEventListener("click", () => {
    if (!state.currentAsset) return;
    const t = currentTaskObj();
    const tpl = t?.add_template || state.templates.find((x) => x.stage_type === "re_add")?.name || "braid_re_add";
    submitComfyJob({ templateName: tpl, assetIds: [state.currentAsset.id] });
  });

  // Save metadata / note
  $("btnSaveMeta").addEventListener("click", async () => {
    if (!state.currentAsset) return;
    state.currentAsset = await api(`/api/assets/${state.currentAsset.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        task_key: state.currentTaskKey,
        facing: $("inpDetFacing").value.trim(),
        framing: $("inpDetFraming").value.trim(),
        camera_angle: $("inpDetCamera").value.trim(),
        note: $("inpDetNote").value,
      }),
    });
    showToast("メタデータ・メモを保存しました");
    renderDetail();
  });

  // Modals open/close
  document.querySelectorAll(".btn-close").forEach((b) => {
    b.addEventListener("click", () => $(b.dataset.close).classList.add("hidden"));
  });

  $("btnOpenImport").addEventListener("click", async () => {
    $("modalImport").classList.remove("hidden");
    $("impFeedback").classList.add("hidden");
    const sug = await api(`/api/projects/suggest-name?base_character=${encodeURIComponent($("impBaseChar").value)}`);
    $("impProjName").value = sug.suggested_name;
  });

  $("btnSuggestName").addEventListener("click", async () => {
    const sug = await api(`/api/projects/suggest-name?base_character=${encodeURIComponent($("impBaseChar").value)}`);
    $("impProjName").value = sug.suggested_name;
  });

  document.querySelectorAll("[data-imp-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-imp-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $("impTabPath").classList.toggle("hidden", btn.dataset.impTab !== "path");
      $("impTabZip").classList.toggle("hidden", btn.dataset.impTab !== "zip");
    });
  });

  $("btnRunImportPath").addEventListener("click", async () => {
    const fb = $("impFeedback");
    fb.textContent = "インポート中...";
    fb.classList.remove("hidden");
    try {
      const res = await api("/api/projects/import", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          project_name: $("impProjName").value.trim(),
          base_character: $("impBaseChar").value.trim(),
          source_dir: $("impSourceDir").value.trim(),
          confirmed_csv: $("impConfirmedCsv").value.trim(),
          prep_csv: $("impPrepCsv").value.trim(),
          batch_csv: $("impBatchCsv").value.trim(),
          adopted_csv: $("impAdoptedCsv").value.trim(),
        }),
      });
      fb.textContent = `取り込み完了: ${res.project.name} (${res.imported} 件取込 / ${res.skipped} 件スキップ)`;
      await loadProjects(res.project.id);
    } catch (err) {
      fb.textContent = `エラー: ${err.message}`;
    }
  });

  $("btnRunImportZip").addEventListener("click", async () => {
    const file = $("impZipFile").files?.[0];
    if (!file) return showToast("ZIP ファイルを選択してください");
    const fb = $("impFeedback");
    fb.textContent = "ZIP アップロード・展開中...";
    fb.classList.remove("hidden");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("project_name", $("impProjName").value.trim());
    fd.append("base_character", $("impBaseChar").value.trim());
    try {
      const res = await api("/api/projects/import-zip", { method: "POST", body: fd });
      fb.textContent = `取り込み完了: ${res.project.name} (${res.imported} 件取込 / ${res.skipped} 件スキップ)`;
      await loadProjects(res.project.id);
    } catch (err) {
      fb.textContent = `エラー: ${err.message}`;
    }
  });

  // Batch modal
  const openBatch = async () => {
    syncTaskDefaultsToBatchUI();
    $("modalBatch").classList.remove("hidden");
    if (state.currentProjectId) {
      const jr = await api(`/api/projects/${state.currentProjectId}/jobs`);
      const list = $("batchJobsList");
      list.innerHTML = "";
      for (const j of jr.jobs || []) {
        const div = document.createElement("div");
        div.className = "job-row";
        div.innerHTML = `<span>#${j.id} [${j.task_key || "braid"}] ${j.template_name} [${j.status}]</span><span>${j.progress}/${j.total} ${j.message || ""}</span>`;
        list.appendChild(div);
      }
    }
  };
  $("btnOpenBatch").addEventListener("click", openBatch);
  $("comfyStatusPill").addEventListener("click", openBatch);
  $("selTemplate").addEventListener("change", applyTemplateDefaults);

  $("btnSaveComfyUrl").addEventListener("click", async () => {
    await api("/api/comfy/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        comfy_url: $("inpComfyUrl").value.trim(),
        auth_token: $("inpComfyToken").value.trim(),
      }),
    });
    await refreshComfyModels();
  });

  $("btnRunBatchJob").addEventListener("click", async () => {
    await submitComfyJob({
      templateName: $("selTemplate").value,
      targetStatus: $("selTargetStatus").value,
    });
    $("modalBatch").classList.add("hidden");
  });

  $("btnRunPrepJob").addEventListener("click", async () => {
    const raw = $("selPrepTarget").value || "re_erase,re_add";
    const statuses = raw.split(",").map((s) => s.trim()).filter(Boolean);
    await submitPrepJob({
      targetStatuses: statuses,
      overwrite: $("chkPrepOverwrite").checked,
    });
    $("modalBatch").classList.add("hidden");
  });

  // Export modal
  $("btnOpenExport").addEventListener("click", () => {
    $("modalExport").classList.remove("hidden");
    $("expFeedback").classList.add("hidden");
  });

  $("btnExportDir").addEventListener("click", async () => {
    if (!state.currentProjectId) return;
    const fb = $("expFeedback");
    fb.textContent = "書き出し中...";
    fb.classList.remove("hidden");
    try {
      const res = await api(`/api/projects/${state.currentProjectId}/export`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task_key: state.currentTaskKey,
          output_dir: $("expOutputDir").value.trim(),
          include_auto_adopted: $("expIncAuto").checked,
          include_adopted: $("expIncAdopt").checked,
          include_framing: $("expIncFraming").checked,
          include_camera_angle: $("expIncCamera").checked,
        }),
      });
      fb.textContent = `書き出し完了 (${res.exported_count} 枚)\n出力先: ${res.output_dir}\nCSV: ${res.manifest_path}`;
    } catch (err) {
      fb.textContent = `エラー: ${err.message}`;
    }
  });

  $("btnExportZip").addEventListener("click", () => {
    if (!state.currentProjectId) return;
    const q = new URLSearchParams({
      task_key: state.currentTaskKey,
      include_auto_adopted: String($("expIncAuto").checked),
      include_adopted: String($("expIncAdopt").checked),
      include_framing: String($("expIncFraming").checked),
      include_camera_angle: String($("expIncCamera").checked),
    });
    window.location.href = `/api/projects/${state.currentProjectId}/export.zip?${q.toString()}`;
  });

  // PSD Help Modal
  $("btnOpenPsdHelp").addEventListener("click", async () => {
    const data = await api("/api/psd-help");
    const tbody = $("psdHelpTableBody");
    tbody.innerHTML = "";
    for (const l of data.layers || []) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td><code>${l.name}</code></td><td>${l.description}</td><td>${l.kind === "mask" ? "白で塗りつぶした領域が処理対象" : "そのまま上描き"}</td>`;
      tbody.appendChild(tr);
    }
    $("modalPsdHelp").classList.remove("hidden");
  });

  // Bulk PSD Drop Import Modal
  const handleBulkPsdFiles = async (fileList) => {
    if (!state.currentProjectId) return showToast("先にスナップショットを選択してください");
    const files = Array.from(fileList || []).filter((f) => f.name.toLowerCase().endsWith(".psd"));
    if (!files.length) return showToast(".psd ファイルを選択してください");

    const sum = $("bulkPsdSummary");
    const tbl = $("bulkPsdResultTable");
    const tbody = $("bulkPsdResultBody");
    sum.textContent = `${files.length} 件の .psd を解析・一括取り込み中...`;
    sum.classList.remove("hidden");
    tbl.classList.add("hidden");
    tbody.innerHTML = "";

    const fd = new FormData();
    for (const f of files) fd.append("files", f);

    try {
      const res = await api(
        `/api/projects/${state.currentProjectId}/psd-bulk?task_key=${encodeURIComponent(state.currentTaskKey)}`,
        { method: "POST", body: fd },
      );
      sum.textContent = `一括取込完了: 全 ${res.total} 件（更新 ${res.updated} / 変更なし ${res.unchanged} / エラー ${res.errors}）`;
      for (const r of res.results || []) {
        const tr = document.createElement("tr");
        const statusLabel = r.status === "updated" ? "✓ 更新" : r.status === "unchanged" ? "− 変更なし" : "✕ エラー";
        tr.innerHTML = `<td><code>${r.file_name}</code></td><td>${r.asset_id ? `#${r.asset_id} [${r.task_key}]` : "-"}</td><td>${statusLabel}</td><td>${r.message}</td>`;
        tbody.appendChild(tr);
      }
      tbl.classList.remove("hidden");
      showToast(`PSD 一括取込: ${res.updated} 件更新しました`);
      await loadProjects(state.currentProjectId, state.currentTaskKey);
      if (state.currentAsset && !$("detailView").classList.contains("hidden")) {
        state.currentAsset = await api(`/api/assets/${state.currentAsset.id}?task_key=${encodeURIComponent(state.currentTaskKey)}`);
        renderDetail();
      }
    } catch (err) {
      sum.textContent = `エラー: ${err.message}`;
    }
  };

  const updateBulkPsdDlInfo = () => {
    const tObj = currentTaskObj();
    const bySt = tObj?.stats?.by_status || {};
    const statuses = ($("selBulkPsdStatuses")?.value || "re_erase,re_add").split(",");
    const total = statuses.reduce((acc, s) => acc + (bySt[s.trim()] || 0), 0);
    $("bulkPsdDlInfo").textContent = `現在の対象部位 [${state.currentTaskKey}] の該当件数: ${total} 枚`;
    $("btnDownloadBulkPsdZip").disabled = total === 0;
  };

  $("btnOpenBulkPsd").addEventListener("click", () => {
    if (!state.currentProjectId) return showToast("先にスナップショットを選択してください");
    $("bulkPsdSummary").classList.add("hidden");
    $("bulkPsdResultTable").classList.add("hidden");
    updateBulkPsdDlInfo();
    $("modalBulkPsd").classList.remove("hidden");
  });

  $("selBulkPsdStatuses").addEventListener("change", updateBulkPsdDlInfo);
  $("btnDownloadBulkPsdZip").addEventListener("click", async () => {
    if (!state.currentProjectId) return;
    const statuses = $("selBulkPsdStatuses").value || "re_erase,re_add";
    const q = new URLSearchParams({
      task_key: state.currentTaskKey,
      statuses,
    });
    try {
      const job = await api(`/api/projects/${state.currentProjectId}/psd-bulk-zip-job?${q.toString()}`, {
        method: "POST",
      });
      $("modalBulkPsd").classList.add("hidden");
      showToast(`PSD ZIP 生成開始 (${job.total} 枚) — 完了後に自動ダウンロードします`);
      startPollingJob(job.id);
    } catch (err) {
      showToast(`エラー: ${err.message}`, 4500);
    }
  });

  const bdz = $("bulkPsdDropZone");
  bdz.addEventListener("click", () => $("inpBulkPsdFiles").click());
  bdz.addEventListener("dragover", (e) => { e.preventDefault(); bdz.classList.add("dragover"); });
  bdz.addEventListener("dragleave", () => bdz.classList.remove("dragover"));
  bdz.addEventListener("drop", (e) => {
    e.preventDefault();
    bdz.classList.remove("dragover");
    handleBulkPsdFiles(e.dataTransfer.files);
  });
  $("inpBulkPsdFiles").addEventListener("change", (e) => {
    handleBulkPsdFiles(e.target.files);
    e.target.value = "";
  });

  // Keyboard shortcuts in detail view (1-5 decisions, Left/Right nav)
  window.addEventListener("keydown", (e) => {
    if ($("detailView").classList.contains("hidden")) return;
    if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName)) return;
    const map = { "1": "adopt", "2": "re_erase", "3": "re_add", "4": "manual_needed", "5": "ng" };
    if (map[e.key]) {
      e.preventDefault();
      applyDecision(map[e.key]);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      openDetailAt(state.currentAssetIndex - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      openDetailAt(state.currentAssetIndex + 1);
    }
  });
}

async function init() {
  bindEvents();
  await loadComfyAndTemplates();
  await loadProjects();
}

init();
