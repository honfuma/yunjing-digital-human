/* ==========================================================================
   云镜数字人直播助手 — 控制台逻辑
   ========================================================================== */
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

let CFG = null;
let S = {};            // mirror of server studio state
let ST = null;         // latest /api/status payload
let driveTab = "audio";
let audioSrc = "tts";
let videoSrc = "file";
let busyCam = false;
let busyTts = false;
let lastCamErr = "";
let lastRenderErr = "";
let lastDrvErr = "";
let prevDrvMode = "idle";
let pollTimer = null;
let alive = true;
const patchTimers = {};
const MIC_KEY = "yunjing_mic_dev";
const UI_KEY = "yunjing_ui_tab";
const PANEL_KEY = "yunjing_panel_group";
const USER_KEY = "yunjing_local_user";
let panelGroup = "queue";
let restarting = false;
let globalDoneUntil = 0;
let lastNeuralJobKey = "";

/* ------------------------------------------------------------------ helpers */
async function api(path, body) {
  let opt = {};
  if (body !== undefined) {
    if (body instanceof Blob) {
      opt = { method: "POST", body, headers: { "Content-Type": body.type || "application/octet-stream" } };
    } else {
      opt = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
    }
  }
  let r;
  try {
    r = await fetch(path, opt);
  } catch (e) {
    throw new Error("无法连接本地服务，请确认「启动云镜数字人.bat」仍在运行");
  }
  let j = null;
  try { j = await r.json(); } catch (e) { /* ignore */ }
  if (!r.ok || !j || j.ok === false) {
    throw new Error((j && j.error) || ("请求失败（" + r.status + "）"));
  }
  return j;
}

function toast(msg, kind = "ok", ms = 2600) {
  const wrap = $("toastWrap");
  const el = document.createElement("div");
  el.className = "toast" + (kind === "warn" ? " warn" : kind === "err" ? " err" : "");
  el.textContent = msg;
  wrap.appendChild(el);
  while (wrap.children.length > 3) wrap.removeChild(wrap.firstChild);
  setTimeout(() => { el.classList.add("out"); setTimeout(() => el.remove(), 300); }, ms);
}

const fmtTime = (sec) => {
  sec = Math.max(0, Number(sec) || 0);
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
};

/* ------------------------------------------------------------------ avatars */
function buildAvatars() {
  const grid = $("avatarGrid");
  const builtin = CFG.avatars.filter((a) => !a.custom);
  grid.innerHTML = builtin.map((a) => {
    return `
      <button class="av-card" data-id="${esc(a.id)}" style="--accent:${esc(a.accent || "#E0A36C")}" title="${esc(a.desc || "")}">
        <span class="av-check"><svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></span>
        <div class="av-thumb"><img src="${esc(a.thumb)}" alt="${esc(a.name)}" draggable="false"></div>
        <div class="av-meta"><div class="av-name">${esc(a.name)}</div><div class="av-role">${esc(a.role || "")}</div></div>
      </button>`;
  }).join("");
  grid.querySelectorAll(".av-card").forEach((btn) => {
    btn.addEventListener("click", () => selectAvatar(btn.dataset.id));
  });

  const cu = CFG.avatars.find((a) => a.custom);
  const card = $("customAvatarCard");
  if (cu) {
    card.hidden = false;
    card.dataset.id = cu.id;
    card.innerHTML = `<img src="${esc(cu.thumb)}?v=${encodeURIComponent(cu.created || "1")}" alt="自定义形象" draggable="false">
      <div><b>自定义形象</b><small>${esc(cu.original_name || "已上传")}</small></div>`;
    card.onclick = () => selectAvatar(cu.id);
  } else {
    card.hidden = true;
    card.innerHTML = "";
    card.onclick = null;
  }
  paintAvatarSelection();
}

function paintAvatarSelection() {
  document.querySelectorAll("#avatarGrid .av-card").forEach((b) => b.classList.toggle("active", b.dataset.id === S.avatar_id));
  const card = $("customAvatarCard");
  if (card && !card.hidden) card.classList.toggle("active", S.avatar_id === "custom");
  const cur = CFG.avatars.find((a) => a.id === S.avatar_id);
  if (cur) {
    $("avatarHint").textContent = cur.custom ? "当前：自定义形象" : "当前：" + cur.name + " · " + (cur.role || "");
  }
}

async function selectAvatar(id) {
  if (!id || id === S.avatar_id) return;
  const cur = CFG.avatars.find((a) => a.id === id);
  try {
    const j = await api("/api/state", { avatar_id: id });
    S.avatar_id = j.state.avatar_id;
    paintAvatarSelection();
    if (j.bound_voice) applyVoiceProfile(j.bound_voice, "已自动切换绑定声音：" + j.bound_voice.name);
    toast("已切换为「" + (cur ? cur.name : id) + "」");
  } catch (e) { toast(e.message, "err", 4000); }
}

async function onAvatarFile(input) {
  const f = input.files && input.files[0];
  if (!f) return;
  if (!/^image\//.test(f.type) && !/\.(png|jpe?g|webp)$/i.test(f.name)) { toast("请选择 PNG / JPG / WebP 图片", "warn"); return; }
  if (f.size > 20 * 1024 * 1024) { toast("图片超过 20MB，请压缩后再上传", "warn"); return; }
  const tile = $("avatarUploadTile");
  const b = tile.querySelector("b");
  const old = b.textContent;
  tile.classList.add("busy");
  b.textContent = "正在识别并抠图…";
  try {
    const j = await api("/api/avatar/upload?name=" + encodeURIComponent(f.name), f);
    CFG.avatars = j.avatars;
    S = Object.assign(S, j.state);
    buildAvatars();
    document.querySelectorAll("#posTabs button").forEach((x) => x.classList.toggle("active", Math.abs(parseFloat(x.dataset.x) - S.avatar_x) < 0.08));
    toast("自定义形象已上线（支持呼吸律动与自动眨眼）", "ok", 3200);
  } catch (e) {
    toast(e.message, "err", 5000);
  } finally {
    tile.classList.remove("busy");
    b.textContent = old;
    input.value = "";
  }
}

/* ------------------------------------------------------------------ background */
function buildSwatches() {
  $("swatches").innerHTML = `<button class="swatch swatch-alpha" id="swAlpha" title="透明背景 · 仅人物本体" aria-label="透明背景"></button>` +
    (CFG.bg_presets || []).map((p) =>
    `<button class="swatch" data-hex="${esc(p.hex)}" title="${esc(p.name)} · ${esc(p.hex)}" style="background:${esc(p.hex)}"></button>`).join("");
  $("swAlpha").addEventListener("click", setBgTransparent);
  $("swatches").querySelectorAll(".swatch[data-hex]").forEach((b) => {
    b.addEventListener("click", () => setBgColor(b.dataset.hex));
  });
}

function paintBg() {
  const isTrans = !!S.bg_transparent;
  const isImg = !isTrans && !!S.bg_image;
  const hex = (S.bg_color || "#143D3B").toUpperCase();
  $("bgHex").textContent = isTrans ? "透明" : (isImg ? "已应用背景图" : hex);
  if (!isTrans && document.activeElement !== $("bgColor")) $("bgColor").value = hex.toLowerCase();
  document.querySelectorAll(".swatch").forEach((b) =>
    b.classList.toggle("active", !isTrans && !!b.dataset.hex && b.dataset.hex.toUpperCase() === hex));
  const swA = $("swAlpha");
  if (swA) swA.classList.toggle("active", isTrans);
  $("btnBgReset").hidden = !(isImg || isTrans);
  const hint = $("bgAlphaHint");
  if (hint) hint.hidden = !isTrans;
  const pm = $("previewMode");
  if (pm) pm.textContent = isTrans ? "预览为透明棋盘格 · 输出为绿幕 / 透明 PNG" : "与虚拟摄像头输出一致";
  if (typeof paintKeyColor === "function" && $("keyColorTabs")) paintKeyColor();
  const snap = $("btnSnapshot");
  if (snap) snap.title = isTrans ? "保存当前透明底 PNG 图片" : "把当前画面保存为 JPG 图片";
}

let bgTimer = null;
async function setBgColor(hex, fromInput) {
  hex = String(hex || "").toUpperCase();
  if (!/^#[0-9A-F]{6}$/.test(hex)) { toast("颜色格式应为 #RRGGBB", "warn"); return; }
  S.bg_color = hex;
  S.bg_image = null;
  S.bg_transparent = false;
  paintBg();
  const send = async () => {
    try {
      const j = await api("/api/state", { bg_color: S.bg_color, bg_image: null, bg_transparent: false });
      S = Object.assign(S, j.state);
      paintBg();
    } catch (e) { toast(e.message, "err", 4000); }
  };
  clearTimeout(bgTimer);
  if (fromInput) {
    bgTimer = setTimeout(send, 130);
  } else {
    if (!fromInput) toast("背景色已切换为 " + hex, "ok", 1400);
    await send();
  }
}

async function setBgTransparent() {
  S.bg_transparent = true;
  S.bg_image = null;
  paintBg();
  try {
    const j = await api("/api/state", { bg_transparent: true, bg_image: null });
    S = Object.assign(S, j.state);
    paintBg();
    toast("透明背景已开启：虚拟摄像头/窗口输出绿幕 #00FF00，截图保存透明 PNG", "ok", 3600);
  } catch (e) {
    toast(e.message, "err", 4200);
  }
}

async function onBgFile(input) {
  const f = input.files && input.files[0];
  if (!f) return;
  if (f.size > 25 * 1024 * 1024) { toast("背景图超过 25MB，请压缩后再上传", "warn"); input.value = ""; return; }
  $("bgHex").textContent = "上传中…";
  try {
    const j = await api("/api/background/upload?name=" + encodeURIComponent(f.name), f);
    S = Object.assign(S, j.state);
    paintBg();
    toast("自定义背景图已应用");
  } catch (e) {
    paintBg();
    toast(e.message, "err", 4500);
  } finally { input.value = ""; }
}

async function resetBg() {
  try {
    const j = await api("/api/background/reset", {});
    S = Object.assign(S, j.state);
    S.bg_transparent = false;
    S.bg_image = null;
    paintBg();
    toast("已恢复纯色影棚背景");
  } catch (e) { toast(e.message, "err", 4000); }
}

/* ------------------------------------------------------------------ overlay & output */
const FIELD_MAP = { brand: "fBrand", eyebrow: "fEyebrow", title: "fTitle", subtitle: "fSubtitle", points: "fPoints", ticker: "fTicker" };

function fillOverlayFields() {
  for (const k in FIELD_MAP) $(FIELD_MAP[k]).value = S[k] || "";
  $("overlayOn").checked = S.overlay_enabled !== false;
  $("overlayFields").classList.toggle("disabled", S.overlay_enabled === false);
  $("bgColor").value = (S.bg_color || "#143D3B").toLowerCase();
}

function onOverlayField(key, val, immediate) {
  S[key] = val;
  clearTimeout(patchTimers[key]);
  const delay = immediate ? 0 : (key === "ticker" || key === "points" ? 260 : 170);
  patchTimers[key] = setTimeout(async () => {
    try {
      await api("/api/state", { [key]: S[key] });
    } catch (e) { toast(e.message, "err", 4000); }
  }, delay);
}

function paintRes() {
  const res = String(S.resolution || "1280x720").toLowerCase();
  const [w, h] = res.split("x");
  $("resChip").textContent = w + " × " + h;
  $("resTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.res === res));
}

async function setResolution(res) {
  if (res === S.resolution) return;
  const label = res === "1920x1080" ? "1080P" : "720P";
  try {
    const j = await api("/api/state", { resolution: res });
    S = Object.assign(S, j.state);
    paintRes();
    const wasOnAir = ST && ST.camera && ST.camera.active;
    toast(wasOnAir ? "已切换为 " + label + "，虚拟摄像头已自动重启" : "输出分辨率已切换为 " + label, "ok", 2800);
  } catch (e) { toast(e.message, "err", 4500); }
}

function paintPos(activeBtn) {
  $("posTabs").querySelectorAll("button").forEach((b) => {
    if (activeBtn) b.classList.toggle("active", b === activeBtn);
    else b.classList.toggle("active", Math.abs(parseFloat(b.dataset.x) - Number(S.avatar_x || 0.655)) < 0.07);
  });
}

async function setPos(x) {
  S.avatar_x = x;
  paintPos();
  try { await api("/api/state", { avatar_x: x }); } catch (e) { toast(e.message, "err", 4000); }
}

/* ------------------------------------------------------------------ devices */
function buildMicDevices() {
  const sel = $("micDevice");
  const list = CFG.audio_inputs || [];
  if (!list.length) {
    sel.innerHTML = `<option value="">未检测到麦克风设备</option>`;
    sel.disabled = true;
    return;
  }
  sel.innerHTML = list.map((d) => `<option value="${d.index}">${esc(d.name)}${d.default ? "（默认）" : ""}</option>`).join("");
  const saved = localStorage.getItem(MIC_KEY);
  const def = list.find((d) => String(d.index) === saved) || list.find((d) => d.default) || list[0];
  if (def) sel.value = String(def.index);
}

function buildCamDevices() {
  const sel = $("camDevice");
  const list = CFG.cameras || [];
  if (!list.length) {
    sel.innerHTML = `<option value="">未检测到物理摄像头</option>`;
    sel.disabled = true;
    $("btnVideoCamStart").disabled = true;
    return;
  }
  sel.innerHTML = list.map((n) => `<option value="${esc(n)}">${esc(n)}</option>`).join("");
}

/* ------------------------------------------------------------------ preview streams */
function loadPreview() {
  const img = $("preview");
  img.onload = () => { $("previewLoading").classList.add("hide"); };
  img.onerror = () => {
    if (!alive) return;
    setTimeout(() => { if (alive) img.src = "/api/stream.mjpg?mode=preview&t=" + Date.now(); }, 900);
  };
  img.src = "/api/stream.mjpg?mode=preview&t=" + Date.now();
}

function loadDriverStream() {
  const img = $("driverStream");
  $("videoPreviewBox").hidden = false;
  img.onerror = () => {
    if (!alive || $("videoPreviewBox").hidden) return;
    setTimeout(() => {
      if (alive && !$("videoPreviewBox").hidden) img.src = "/api/driver/stream.mjpg?t=" + Date.now();
    }, 1000);
  };
  img.src = "/api/driver/stream.mjpg?t=" + Date.now();
}

function clearDriverPreview() {
  $("videoPreviewBox").hidden = true;
  const img = $("driverStream");
  img.onerror = null;
  img.removeAttribute("src");
}

/* ------------------------------------------------------------------ status polling */
function applyStatus(st) {
  if (!st) return;
  ST = st;
  const cam = st.camera || {}, r = st.render || {}, d = st.driver || {};
  const active = !!cam.active;

  document.body.classList.toggle("on-air", active);
  const installed = cam.installed !== false;
  $("camChip").classList.toggle("warn", !installed);
  $("camChipText").textContent = installed ? (active ? "正在输出" : "已就绪") : "驱动未安装";

  $("btnCameraText").textContent = active ? "停止虚拟摄像头" : "启动虚拟摄像头";
  $("btnCameraSub").textContent = active ? "正在向直播伴侣输出数字人画面" : "让直播伴侣识别为本地摄像头";
  $("outDevice").textContent = cam.device || CFG.camera.name;
  $("outState").textContent = active ? "ON AIR" : (installed ? "未启动" : "未安装");
  $("outHint").textContent = active
    ? `在直播伴侣中「添加摄像头」→ 选择「${cam.device}」，分辨率 ${cam.width || "-"}×${cam.height || "-"} / 30fps。`
    : "启动后，在直播伴侣的「添加摄像头」中选择该设备；也可以先在右侧试播数字人。";
  $("statFrames").textContent = Number(cam.frames_sent || 0).toLocaleString();
  $("statFps").textContent = r.fps ? Math.round(r.fps) : "--";
  $("fpsChip").textContent = (r.fps ? Math.round(r.fps) : 30) + " FPS";
  if (r.resolution && r.resolution.length === 2) $("resChip").textContent = r.resolution[0] + " × " + r.resolution[1];
  if (Number(r.frame_count || 0) > 0) $("previewLoading").classList.add("hide");

  if (cam.error && cam.error !== lastCamErr) { toast("虚拟摄像头：" + cam.error, "err", 5200); lastCamErr = cam.error; }
  if (!cam.error) lastCamErr = "";
  if (r.error && r.error !== lastRenderErr) { toast("画面渲染异常：" + r.error, "err", 5200); lastRenderErr = r.error; }
  if (!r.error) lastRenderErr = "";

  applyDriverStatus(d);
  updateGlobalProgress();
  if (typeof applyStatusExtras === "function") applyStatusExtras(st);
}

/* ------------------------------------------------------------------ bottom global progress */
function updateGlobalProgress() {
  const bar = $("globalProgressBar");
  if (!bar) return;
  const track = $("globalProgressTrack");
  const sb = $("statusBar");
  const labelEl = $("globalProgressText");
  const pctEl = $("globalProgressPct");
  const metaEl = $("globalProgressMeta");
  const setBar = (pct, indeterminate, kind, label, meta) => {
    sb.classList.toggle("busy", kind === "busy");
    sb.classList.toggle("err", kind === "err");
    track.classList.toggle("indeterminate", !!indeterminate);
    if (indeterminate) {
      bar.style.width = "";
      pctEl.textContent = "…";
    } else {
      const p = Math.max(0, Math.min(100, pct));
      bar.style.width = p.toFixed(1) + "%";
      pctEl.textContent = Math.round(p) + "%";
    }
    labelEl.textContent = label;
    if (meta != null) metaEl.textContent = meta;
  };
  const version = (CFG && CFG.app && CFG.app.version) ? "v" + CFG.app.version : "v2.1.3";
  const eng = ST && ST.render ? ST.render : {};
  const meta = `${version} · ${eng.fps ? Math.round(eng.fps) : 30} FPS`;

  /* 1) 神经引擎后台任务优先显示 */
  const job = NEURAL && NEURAL.job;
  if (job && job.kind && job.state && job.state !== "idle") {
    const jLabel = NEURAL_JOB_LABEL[job.kind] || job.kind;
    const key = job.kind + ":" + job.state + ":" + Math.round((Number(job.progress) || 0) * 100);
    if (key !== lastNeuralJobKey) {
      lastNeuralJobKey = key;
      if (job.state === "done") {
        globalDoneUntil = Date.now() + 4500;
        setTimeout(updateGlobalProgress, 4600);
      }
    }
    if (job.state === "running" || job.state === "cancelling") {
      const p = Math.max(0, Math.min(1, Number(job.progress) || 0));
      setBar(p * 100, p <= 0, "busy",
        `${jLabel} · ${job.state === "cancelling" ? "正在取消…" : (job.message || "进行中")}`,
        `${meta} · 神经引擎`);
      return;
    }
    if (job.state === "failed") {
      setBar(Math.max(0, Math.min(1, Number(job.progress) || 0)) * 100, false, "err",
        `${jLabel} · 失败${job.error ? "：" + job.error : ""}`, `${meta} · 神经引擎`);
      return;
    }
    if (job.state === "done" && Date.now() < globalDoneUntil) {
      setBar(100, false, "idle", `${jLabel} · 已完成`, `${meta} · 神经引擎`);
      return;
    }
    if (job.state === "cancelled" && Date.now() < globalDoneUntil) {
      setBar(Math.max(0, Math.min(1, Number(job.progress) || 0)) * 100, false, "idle",
        `${jLabel} · 已取消`, `${meta} · 神经引擎`);
      return;
    }
  }

  /* 2) 语音试播 / 队列播报 */
  const d = (ST && ST.driver) || {};
  const q = (ST && ST.queue) || {};
  const qCount = Array.isArray(q.pending) ? q.pending.length : 0;
  if (d.mode === "audio" && d.source === "playback") {
    const p = Math.max(0, Math.min(1, Number(d.progress) || 0));
    const cur = q.current && q.current.title ? ` · ${q.current.title}` : "";
    setBar(p * 100, false, "busy",
      `正在播报${cur} · ${fmtTime(d.position)} / ${fmtTime(d.duration)}${d.loop ? " · 循环" : ""}`,
      `${meta} · 队列 ${qCount} 条`);
    return;
  }
  if (d.loading) {
    setBar(0, true, "busy", `准备中 · ${d.label || "正在合成语音"}`, `${meta} · 请稍候`);
    return;
  }

  /* 3) 虚拟摄像头输出中 */
  if (ST && ST.camera && ST.camera.active) {
    setBar(100, false, "busy", `正在输出虚拟摄像头 · ON AIR · ${ST.camera.width || 1280}×${ST.camera.height || 720}`,
      `${meta} · 已输出 ${Number(ST.camera.frames_sent || 0).toLocaleString()} 帧`);
    return;
  }

  /* 4) 空闲 */
  const paused = q.paused ? " · 队列已暂停" : "";
  setBar(0, false, "idle", `就绪 · 等待任务${paused}`, meta);
}

function applyDriverStatus(d) {
  const mode = d.mode || "idle";
  const src = d.source || "";
  const loading = !!d.loading;

  // badge
  const badge = $("driverBadge");
  badge.className = mode === "idle" ? "badge-idle" : "badge-live";
  badge.textContent = loading ? "准备中…" : mode === "idle" ? "待机" : (mode === "audio" ? (d.drive_mode === "text" ? "文字驱动中" : "音频驱动回退中") : "视频驱动中");

  // error toast
  if (d.error && d.error !== lastDrvErr) { toast("驱动中断：" + d.error, "err", 5200); lastDrvErr = d.error; }
  if (!d.error) lastDrvErr = "";

  /* ---- audio ---- */
  const ttsOn = mode === "audio" && src === "playback";
  const micOn = mode === "audio" && src === "mic";
  $("btnTtsStop").hidden = !ttsOn;
  $("btnMicStop").hidden = !micOn;
  $("btnMicStart").hidden = micOn;
  $("btnTtsPlay").disabled = busyTts || ttsOn || loading;
  $("btnMicStart").disabled = loading || !(CFG.audio_inputs || []).length;
  $("micDevice").disabled = micOn || !(CFG.audio_inputs || []).length;

  if (ttsOn) {
    const p = Math.max(0, Math.min(1, Number(d.progress) || 0));
    $("ttsProgressBar").style.width = (p * 100).toFixed(1) + "%";
    $("ttsStatusText").textContent = "正在播放 · " + (d.label || "音频驱动") + (d.loop ? " · 循环" : "");
    $("ttsTimeText").textContent = fmtTime(d.position) + " / " + fmtTime(d.duration);
  } else if (!ttsOn) {
    if ($("ttsStatusText").textContent.indexOf("正在播放") === 0 || mode === "idle") {
      $("ttsStatusText").textContent = loading ? "正在合成语音…" : "未播放";
      $("ttsTimeText").textContent = "00:00 / 00:00";
      $("ttsProgressBar").style.width = "0%";
    }
  }

  if (micOn) {
    const lv = Math.max(0, Math.min(1, Number(d.level) || 0));
    $("micMeter").style.width = (lv * 100).toFixed(1) + "%";
    $("micState").textContent = d.calibrating ? "校准环境噪音…" : (lv > 0.1 ? "正在拾音" : "安静 · 等待说话");
  } else {
    $("micMeter").style.width = "0%";
    if (mode !== "audio") $("micState").textContent = "等待开启";
    else $("micState").textContent = "等待开启";
  }

  /* ---- video ---- */
  const videoOn = mode === "video";
  $("btnVideoStop").hidden = !videoOn;
  $("btnVideoCamStart").disabled = loading || !(CFG.cameras || []).length;
  if (videoOn) {
    if ($("videoPreviewBox").hidden) loadDriverStream();
    const pill = $("trackState");
    const b = pill.querySelector("b");
    if (loading || d.face_found === undefined) {
      pill.classList.remove("lost");
      b.textContent = "正在分析画面…";
    } else if (d.face_found) {
      pill.classList.remove("lost");
      b.textContent = "已锁定人脸 · 口型同步中";
    } else {
      pill.classList.add("lost");
      b.textContent = "未检测到人脸 · 改用画面律动";
    }
  } else if (!videoOn && !$("videoPreviewBox").hidden) {
    clearDriverPreview();
  }

  // driver ended on its own (e.g. finished playback or error)
  if (mode === "idle" && prevDrvMode !== "idle") {
    $("ttsProgressBar").style.width = "0%";
    $("ttsStatusText").textContent = "未播放";
    $("ttsTimeText").textContent = "00:00 / 00:00";
    $("micMeter").style.width = "0%";
    $("micState").textContent = "等待开启";
    clearDriverPreview();
  }
  prevDrvMode = mode;
}

async function poll() {
  if (!alive) return;
  try {
    const st = await api("/api/status");
    if (alive) applyStatus(st);
  } catch (e) {
    /* server may be restarting; keep quiet for a moment */
  }
}

/* ------------------------------------------------------------------ camera control */
async function toggleCamera() {
  if (busyCam) return;
  busyCam = true;
  const active = !!(ST && ST.camera && ST.camera.active);
  try {
    const j = await api(active ? "/api/camera/stop" : "/api/camera/start", {});
    applyStatus(j.status);
    if (active) toast("虚拟摄像头已停止输出");
    else toast("虚拟摄像头已启动，请在直播伴侣「添加摄像头」中选择「云镜数字人摄像头」", "ok", 4200);
  } catch (e) {
    toast(e.message, "err", 5200);
  } finally {
    busyCam = false;
  }
}

async function snapshot() {
  try {
    const ts = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    const trans = !!S.bg_transparent;
    const ext = trans ? "png" : "jpg";
    const name = `云镜直播画面_${ts.getFullYear()}${pad(ts.getMonth() + 1)}${pad(ts.getDate())}_${pad(ts.getHours())}${pad(ts.getMinutes())}${pad(ts.getSeconds())}.${ext}`;
    const r = await fetch((trans ? "/api/frame.png" : "/api/frame.jpg") + "?ts=" + Date.now());
    if (!r.ok) throw new Error("画面尚未就绪");
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 4000);
    toast("已保存当前画面：" + name, "ok", 2800);
  } catch (e) { toast("截图失败：" + e.message, "err", 4000); }
}

/* ------------------------------------------------------------------ driver actions */
async function stopDriver(quiet) {
  try {
    const j = await api("/api/idle", {});
    clearDriverPreview();
    applyStatus(j.status);
    if (!quiet) toast("已停止驱动，数字人回到待机状态");
  } catch (e) { if (!quiet) toast(e.message, "err", 4000); }
}

async function playTts() {
  const text = $("ttsText").value.trim();
  if (text.length < 2) { toast("请先输入试播文案", "warn"); return; }
  if (busyTts) return;
  busyTts = true;
  const btn = $("btnTtsPlay");
  const old = btn.innerHTML;
  btn.disabled = true;
  btn.textContent = "正在合成语音…";
  $("ttsStatusText").textContent = "正在合成语音…";
  try {
    const j = await api("/api/audio/tts", { text, ...voiceBody(), loop: $("ttsLoop").checked });
    applyStatus(j.status);
    toast(j.viseme ? "开始试播：神经网络语音 + 拼音音节口型同步" : (j.word_sync ? "开始试播：神经网络语音 + 逐词口型同步" : "开始试播：数字人正在朗读文案并同步口型"), "ok", 2600);
  } catch (e) {
    $("ttsStatusText").textContent = "未播放";
    toast(e.message, "err", 5200);
  } finally {
    busyTts = false;
    btn.innerHTML = old;
    btn.disabled = false;
    setTimeout(poll, 120);
  }
}

async function uploadAudio(file) {
  if (!file) return;
  if (file.size > 100 * 1024 * 1024) { toast("音频超过 100MB，请压缩后再上传", "warn"); return; }
  $("ttsStatusText").textContent = "正在上传并解码音频…";
  try {
    const j = await api("/api/audio/file?name=" + encodeURIComponent(file.name), file);
    applyStatus(j.status);
    toast("已开始播放上传的音频：" + file.name, "ok", 2800);
  } catch (e) {
    $("ttsStatusText").textContent = "未播放";
    toast(e.message, "err", 5200);
  }
}

async function startMic() {
  const sel = $("micDevice");
  if (!sel.value && sel.disabled) { toast("未检测到可用的麦克风输入设备", "warn"); return; }
  const dev = sel.value === "" ? null : parseInt(sel.value, 10);
  if (dev !== null) localStorage.setItem(MIC_KEY, String(dev));
  const sens = parseFloat($("micSens").value) || 1.0;
  try {
    const j = await api("/api/audio/mic/start", { device: dev, sensitivity: sens });
    applyStatus(j.status);
    toast("麦克风已开启，请正常说话（约 0.7 秒后完成降噪校准）", "ok", 3000);
  } catch (e) { toast(e.message, "err", 5200); }
}

async function handleVideoFile(file) {
  if (!file) return;
  if (!/^video\//.test(file.type) && !/\.(mp4|mov|webm|avi|mkv|m4v)$/i.test(file.name)) { toast("请选择视频文件（MP4 / MOV / WebM / AVI 等）", "warn"); return; }
  if (file.size > 300 * 1024 * 1024) { toast("视频超过 300MB，请压缩或剪短后再上传", "warn"); return; }
  const dz = $("videoDrop");
  const b = dz.querySelector("b");
  const old = b.textContent;
  dz.classList.add("busy");
  b.textContent = "正在上传并解析视频…";
  $("trackState").querySelector("b").textContent = "正在分析画面…";
  try {
    const j = await api("/api/video/upload?name=" + encodeURIComponent(file.name), file);
    applyStatus(j.status);
    if (j.status && j.status.driver && j.status.driver.mode === "video") {
      loadDriverStream();
      toast("动作捕捉已启动：" + file.name, "ok", 3200);
    }
  } catch (e) {
    toast(e.message, "err", 5600);
  } finally {
    dz.classList.remove("busy");
    b.textContent = old;
    $("videoFile").value = "";
    $("videoFile2").value = "";
  }
}

async function startVideoCamera() {
  const sel = $("camDevice");
  if (!sel.value) { toast("未检测到可用的物理摄像头", "warn"); return; }
  try {
    const j = await api("/api/video/start", { source: "camera", name: sel.value });
    applyStatus(j.status);
    loadDriverStream();
    toast("已开启摄像头动作捕捉：" + sel.value, "ok", 3000);
  } catch (e) { toast(e.message, "err", 5200); }
}

/* ------------------------------------------------------------------ tabs */
function setDriveTab(mode) {
  driveTab = mode;
  $("driveTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("paneAudio").hidden = mode !== "audio";
  $("paneVideo").hidden = mode !== "video";
  $("paneIdle").hidden = mode !== "idle";
  try { localStorage.setItem(UI_KEY, mode); } catch (e) { /* ignore */ }
  const activeMode = ST && ST.driver ? ST.driver.mode : "idle";
  if (mode === "idle") {
    if (activeMode !== "idle") stopDriver(true);
  } else if (activeMode !== "idle" && activeMode !== mode) {
    stopDriver(true);
  }
}

function setAudioSrc(src) {
  audioSrc = src;
  $("audioSrcTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.src === src));
  $("audioTtsBox").hidden = src !== "tts";
  $("audioMicBox").hidden = src !== "mic";
  const d = ST && ST.driver;
  if (d && d.mode === "audio") {
    const cur = d.source === "mic" ? "mic" : "tts";
    if (cur !== src) stopDriver(true);
  }
}

function setVideoSrc(src) {
  videoSrc = src;
  $("videoSrcTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.vsrc === src));
  $("videoFileBox").hidden = src !== "file";
  $("videoCamBox").hidden = src !== "camera";
  const d = ST && ST.driver;
  if (d && d.mode === "video") {
    const cur = d.source === "camera" ? "camera" : "file";
    if (cur !== src) stopDriver(true);
  }
}

/* ------------------------------------------------------------------ guide & shutdown */
function showGuide() {
  $("guideModal").hidden = false;
  $("guideNever").checked = localStorage.getItem("yunjing_guide_off") === "1";
}
function closeGuide() {
  $("guideModal").hidden = true;
  if ($("guideNever").checked) localStorage.setItem("yunjing_guide_off", "1");
  localStorage.setItem("yunjing_guide_seen", "1");
}
function maybeShowGuide() {
  if (location.hash.indexOf("noguide") >= 0) return;
  if (localStorage.getItem("yunjing_guide_off") === "1") return;
  if (localStorage.getItem("yunjing_guide_seen") === "1") return;
  setTimeout(() => { if (alive && $("guideModal").hidden) showGuide(); }, 500);
}

async function shutdown() {
  alive = false;
  clearInterval(pollTimer);
  try { await fetch("/api/shutdown", { method: "POST" }); } catch (e) { /* ignore */ }
  $("preview").removeAttribute("src");
  clearDriverPreview();
  $("byeMask").hidden = false;
}

/* ------------------------------------------------------------------ v2.1.2 panel tabs / menubar */
function setPanelGroup(group, save = true) {
  if (!["queue", "settings", "model"].includes(group)) group = "queue";
  panelGroup = group;
  document.querySelectorAll("#panelTabs .panel-tab").forEach((b) => {
    const on = b.dataset.group === group;
    b.classList.toggle("active", on);
    b.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.querySelectorAll("#panelScroll .block[data-group]").forEach((sec) => {
    sec.hidden = sec.dataset.group !== group;
  });
  const sc = $("panelScroll");
  if (sc) sc.scrollTop = 0;
  if (save) { try { localStorage.setItem(PANEL_KEY, group); } catch (e) { /* ignore */ } }
}

function currentLocalUser() {
  try { return localStorage.getItem(USER_KEY) || ""; } catch (e) { return ""; }
}

function paintLoginState() {
  const name = currentLocalUser();
  const btn = $("btnMenuLogin");
  const txt = $("menuLoginText");
  if (!btn || !txt) return;
  btn.classList.toggle("logged", !!name);
  txt.textContent = name ? "已登录 · " + name : "登录";
  btn.title = name ? "本地账号：" + name + "（点击修改）" : "登录账号";
  const lo = $("loginLogout");
  if (lo) lo.hidden = !name;
}

function openLoginModal() {
  const name = currentLocalUser();
  $("loginName").value = name;
  $("loginModal").hidden = false;
  paintLoginState();
  setTimeout(() => { try { $("loginName").focus(); } catch (e) { /* ignore */ } }, 30);
}

function closeLoginModal() { $("loginModal").hidden = true; }

function submitLogin() {
  const name = ($("loginName").value || "").trim();
  if (!name) { toast("请输入账号或昵称", "warn"); return; }
  try { localStorage.setItem(USER_KEY, name.slice(0, 24)); } catch (e) { /* ignore */ }
  closeLoginModal();
  paintLoginState();
  toast("已登录：" + name.slice(0, 24) + "（本地账号）", "ok", 2400);
}

function logoutLocal() {
  try { localStorage.removeItem(USER_KEY); } catch (e) { /* ignore */ }
  $("loginName").value = "";
  closeLoginModal();
  paintLoginState();
  toast("已退出登录", "ok", 1800);
}

function showVersionModal() {
  const ver = (CFG && CFG.app && CFG.app.version) ? "v" + CFG.app.version : "v2.1.3";
  $("versionInfoApp").textContent = ver;
  $("versionModal").hidden = false;
}
function closeVersionModal() { $("versionModal").hidden = true; }

async function restartApp() {
  if (restarting) return;
  restarting = true;
  toast("正在重启云镜本地服务…", "ok", 2600);
  let oldPid = 0;
  try {
    const r = await fetch("/api/ping", { cache: "no-store" });
    const j = await r.json();
    oldPid = Number(j && j.pid) || 0;
  } catch (e) { /* ignore */ }
  alive = false;
  clearInterval(pollTimer);
  try { await fetch("/api/restart", { method: "POST", cache: "no-store" }); } catch (e) { /* ignore */ }
  let back = false;
  for (let i = 0; i < 60; i++) {
    await new Promise((res) => setTimeout(res, 600));
    try {
      const r = await fetch("/api/ping", { cache: "no-store" });
      const j = await r.json();
      if (j && j.ok && Number(j.pid) !== oldPid) { back = true; break; }
    } catch (e) { /* server down, keep waiting */ }
  }
  if (back) {
    location.reload();
    return;
  }
  restarting = false;
  alive = true;
  pollTimer = setInterval(poll, 500);
  toast("重启超时，请关闭窗口后重新双击「启动云镜数字人.bat」", "err", 6000);
}

/* ------------------------------------------------------------------ bindings */
function bindAll() {
  // guide modal
  $("guideClose").addEventListener("click", closeGuide);
  $("guideOk").addEventListener("click", closeGuide);
  $("guideModal").addEventListener("click", (e) => { if (e.target === $("guideModal")) closeGuide(); });
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!$("guideModal").hidden) closeGuide();
    if (!$("loginModal").hidden) closeLoginModal();
    if (!$("versionModal").hidden) closeVersionModal();
  });

  // software menu bar
  $("btnMenuSettings").addEventListener("click", () => setPanelGroup("settings"));
  $("btnMenuGuide").addEventListener("click", showGuide);
  $("btnMenuLogin").addEventListener("click", openLoginModal);
  $("btnMenuRestart").addEventListener("click", restartApp);
  $("btnMenuShutdown").addEventListener("click", shutdown);
  $("btnMenuVersion").addEventListener("click", showVersionModal);

  // login modal
  $("loginClose").addEventListener("click", closeLoginModal);
  $("loginCancel").addEventListener("click", closeLoginModal);
  $("loginSubmit").addEventListener("click", submitLogin);
  $("loginLogout").addEventListener("click", logoutLocal);
  $("loginModal").addEventListener("click", (e) => { if (e.target === $("loginModal")) closeLoginModal(); });
  $("loginName").addEventListener("keydown", (e) => { if (e.key === "Enter") submitLogin(); });

  // version modal
  $("versionClose").addEventListener("click", closeVersionModal);
  $("versionModal").addEventListener("click", (e) => { if (e.target === $("versionModal")) closeVersionModal(); });

  // right panel category tabs (队列 / 设置 / 大模型)
  $("panelTabs").querySelectorAll(".panel-tab").forEach((b) =>
    b.addEventListener("click", () => setPanelGroup(b.dataset.group)));

  // stage
  $("btnCamera").addEventListener("click", toggleCamera);
  $("btnSnapshot").addEventListener("click", snapshot);

  // avatars
  $("avatarFile").addEventListener("change", (e) => onAvatarFile(e.target));
  $("avatarUploadTile").addEventListener("dragover", (e) => { e.preventDefault(); });
  $("avatarUploadTile").addEventListener("drop", (e) => {
    e.preventDefault();
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) { $("avatarFile").files = e.dataTransfer.files; onAvatarFile($("avatarFile")); }
  });

  // drive tabs
  $("driveTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setDriveTab(b.dataset.mode)));
  $("audioSrcTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setAudioSrc(b.dataset.src)));
  $("videoSrcTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setVideoSrc(b.dataset.vsrc)));

  // audio
  $("ttsText").value = CFG.default_script || "";
  $("btnTtsPlay").addEventListener("click", playTts);
  $("btnTtsStop").addEventListener("click", () => stopDriver(false));
  $("audioFile").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; uploadAudio(f); });

  $("btnMicStart").addEventListener("click", startMic);
  $("btnMicStop").addEventListener("click", () => stopDriver(false));
  $("micSens").addEventListener("input", () => { $("micSensText").textContent = parseFloat($("micSens").value).toFixed(2) + "×"; });
  const ttsRate = $("ttsRate");
  if (ttsRate) {
    const showRate = () => { const v = parseInt(ttsRate.value, 10); $("ttsRateText").textContent = (v > 0 ? "+" : "") + v + "%"; };
    ttsRate.addEventListener("input", showRate);
    showRate();
  }
  const ttsPitch = $("ttsPitch");
  if (ttsPitch) {
    const showPitch = () => { const v = parseInt(ttsPitch.value, 10); $("ttsPitchText").textContent = (v > 0 ? "+" : "") + v + " Hz"; };
    ttsPitch.addEventListener("input", showPitch);
    showPitch();
  }
  const btnLive = $("btnLiveStart");
  if (btnLive) {
    btnLive.addEventListener("click", async () => {
      const text = $("ttsText").value.trim();
      if (text.length < 2) { toast("请先在右侧「试播文案」填写要循环口播的内容", "warn"); return; }
      const old = btnLive.innerHTML;
      btnLive.disabled = true;
      btnLive.textContent = "正在开播…";
      try {
        const j = await api("/api/live/start", { text, ...voiceBody() });
        applyStatus(j.status);
        const c = j.checks || {};
        let msg = c.ready ? "已开播：虚拟摄像头 ON AIR" : "已启动，部分自检未通过";
        msg += " · 实时 " + (c.render_fps || 0) + " FPS";
        msg += c.stage_window_open ? " · 纯净窗口已打开" : " · 纯净窗口未打开";
        msg += c.playback_active ? " · 循环口播中" : " · 口播未播放";
        const tb = c.taobao_window_capture || {};
        if (tb.bound) msg += " · 淘宝窗口采集已绑定";
        else if (tb.available) msg += " · 请在淘宝工作台窗口采集里选择「云镜数字人直播画面」";
        toast(msg, c.ready ? "ok" : "warn", 6800);
      } catch (e) {
        toast(e.message, "err", 5200);
      } finally {
        btnLive.innerHTML = old;
        btnLive.disabled = false;
        setTimeout(poll, 200);
      }
    });
  }
  const btnStage = $("btnStageWindow");
  if (btnStage) {
    btnStage.addEventListener("click", async () => {
      try {
        await api("/api/stage/window", {});
        toast("已打开「云镜数字人直播画面」窗口：淘宝工作台 → 添加素材 → 窗口采集 → 选择该窗口", "ok", 5200);
      } catch (e) { toast(e.message, "err", 4200); }
    });
  }
  $("micSens").addEventListener("change", () => {
    const d = ST && ST.driver;
    if (d && d.mode === "audio" && d.source === "mic") startMic();
  });

  // video
  $("videoFile").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) handleVideoFile(f); });
  $("videoFile2").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) handleVideoFile(f); });
  const dz = $("videoDrop");
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => {
    const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleVideoFile(f);
  });
  $("btnVideoCamStart").addEventListener("click", startVideoCamera);
  $("btnVideoStop").addEventListener("click", () => stopDriver(false));

  // background
  $("bgColor").addEventListener("input", (e) => setBgColor(e.target.value, true));
  $("bgFile").addEventListener("change", (e) => onBgFile(e.target));
  $("btnBgReset").addEventListener("click", resetBg);
  $("posTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setPos(parseFloat(b.dataset.x))));

  // overlay fields
  for (const k in FIELD_MAP) {
    $(FIELD_MAP[k]).addEventListener("input", (e) => onOverlayField(k, e.target.value, false));
  }
  $("overlayOn").addEventListener("change", () => {
    const on = $("overlayOn").checked;
    $("overlayFields").classList.toggle("disabled", !on);
    onOverlayField("overlay_enabled", on, true);
  });

  // resolution
  $("resTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", () => setResolution(b.dataset.res)));

  // prevent browser from opening dropped files anywhere else
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  try {
    CFG = await api("/api/config");
  } catch (e) {
    $("previewLoading").innerHTML = `<div style="text-align:center;padding:24px;line-height:1.9"><b style="color:#ff8b8b;font-size:15px">无法连接本地渲染服务</b><br><span style="font-size:12px;color:#9fb0c8">${esc(e.message)}<br>请关闭本窗口，重新双击「启动云镜数字人.bat」。</span></div>`;
    return;
  }
  S = Object.assign({}, CFG.state);
  try { ST = await api("/api/status"); } catch (e) { ST = null; }

  bindAll();
  buildAvatars();
  buildSwatches();
  buildMicDevices();
  buildCamDevices();
  fillOverlayFields();
  paintBg();
  paintRes();
  paintPos();

  // v2.1.2: menu version / local login / saved right-panel category
  const ver = (CFG.app && CFG.app.version) ? "v" + CFG.app.version : "v2.1.3";
  if ($("menuVersion")) $("menuVersion").textContent = ver;
  if ($("versionInfoApp")) $("versionInfoApp").textContent = ver;
  paintLoginState();
  let savedGroup = "queue";
  try { savedGroup = localStorage.getItem(PANEL_KEY) || "queue"; } catch (e) { /* ignore */ }
  if (!["queue", "settings", "model"].includes(savedGroup)) savedGroup = "queue";
  setPanelGroup(savedGroup, false);

  $("micSensText").textContent = parseFloat($("micSens").value).toFixed(2) + "×";

  // initial tabs
  let savedTab = "audio";
  try { savedTab = localStorage.getItem(UI_KEY) || "audio"; } catch (e) { /* ignore */ }
  if (!["audio", "video", "idle"].includes(savedTab)) savedTab = "audio";
  driveTab = savedTab;
  $("driveTabs").querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.mode === driveTab));
  $("paneAudio").hidden = driveTab !== "audio";
  $("paneVideo").hidden = driveTab !== "video";
  $("paneIdle").hidden = driveTab !== "idle";
  setAudioSrc("tts");
  setVideoSrc("file");

  initPanels();
  loadPreview();
  if (ST) applyStatus(ST);
  pollTimer = setInterval(poll, 500);
  maybeShowGuide();
}

window.addEventListener("DOMContentLoaded", boot);

/* ==========================================================================
   v1.4.0: 话术库 / 弹幕互动 / 声音管理 / 口型同步管理
   ========================================================================== */
let SCRIPTS = [];
let SCRIPT_CATS = ["开场", "产品", "促单", "答疑", "结尾", "自定义"];
let RULES = [];
let RULE_SETTINGS = { reply_policy: "queue", cooldown_sec: 8 };
let VOICES = [];
let DEFAULT_VOICE_ID = null;
let VOICE_CATALOG = [];
let LIPSYNC = { offset_ms: 60, amplitude: 1, attack_ms: 18, release_ms: 70, close_threshold: 0.06, round_strength: 1, mouth_width: 1, drive_mode: "text" };
let editingScriptId = null;
let editingRuleId = null;
let editingVoiceId = null;
let danmakuSimTimer = null;
const danmakuSeen = new Set();

function voiceBody() {
  return {
    voice_id: $("ttsVoice").value || undefined,
    rate: parseInt($("ttsRate").value, 10) || 0,
    pitch: parseInt($("ttsPitch").value, 10) || 0,
    volume: parseInt($("ttsVolume").value, 10),
  };
}

function paintTtsSliders() {
  const r = parseInt($("ttsRate").value, 10);
  $("ttsRateText").textContent = (r > 0 ? "+" : "") + r + "%";
  const p = parseInt($("ttsPitch").value, 10);
  $("ttsPitchText").textContent = (p > 0 ? "+" : "") + p + " Hz";
  $("ttsVolumeText").textContent = $("ttsVolume").value + "%";
}

function applyVoiceProfile(v, note) {
  if (!v) return;
  if (VOICES.some((x) => x.id === v.id)) $("ttsVoice").value = v.id;
  $("ttsRate").value = v.rate;
  $("ttsPitch").value = v.pitch;
  $("ttsVolume").value = v.volume;
  paintTtsSliders();
  if (note) toast(note, "ok", 2400);
}

/* ------------------------------------------------------------------ scripts */
function renderScripts() {
  const q = ($("scriptSearch").value || "").trim();
  const cat = $("scriptCatFilter").value;
  const list = SCRIPTS.filter((s) =>
    (!cat || s.category === cat) && (!q || (s.title + s.text).indexOf(q) >= 0));
  const box = $("scriptList");
  if (!list.length) {
    box.innerHTML = `<div class="list-empty">没有符合条件的话术，在下方编辑器新建一条吧</div>`;
    return;
  }
  box.innerHTML = list.map((s) => `
    <div class="list-item" data-id="${esc(s.id)}">
      <div class="li-head"><span class="li-title">${esc(s.title)}</span><span class="li-tag">${esc(s.category)}</span><span class="li-tag ${s.product_id && s.product_id !== CURRENT_PRODUCT_ID ? "mismatch" : "product"}">${esc(productName(s.product_id))}${s.product_id && s.product_id !== CURRENT_PRODUCT_ID ? " · 与在播不匹配" : ""}</span></div>
      <div class="li-text">${esc(s.text)}</div>
      <div class="li-actions">
        <button class="mini-act primary" data-act="speak">播报</button>
        <button class="mini-act" data-act="enqueue">加入队列</button>
        <button class="mini-act" data-act="edit">编辑</button>
        <button class="mini-act danger" data-act="del">删除</button>
      </div>
    </div>`).join("");
  box.querySelectorAll(".list-item").forEach((el) => {
    const s = SCRIPTS.find((x) => x.id === el.dataset.id);
    el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => scriptAction(s, b.dataset.act)));
  });
}

async function scriptAction(s, act) {
  if (!s) return;
  try {
    if (act === "speak") {
      await api("/api/queue/play", { items: [{ text: s.text, title: s.title, script_id: s.id, product_id: s.product_id || null }], loop: $("queueLoop").checked, ...voiceBody() });
      toast("开始播报：" + s.title, "ok", 2000);
    } else if (act === "enqueue") {
      await api("/api/queue/add", { items: [{ text: s.text, title: s.title, script_id: s.id, product_id: s.product_id || null }], loop: $("queueLoop").checked, ...voiceBody() });
      toast("已加入播报队列：" + s.title, "ok", 2000);
    } else if (act === "edit") {
      editingScriptId = s.id;
      $("scriptTitle").value = s.title;
      $("scriptCategory").value = s.category;
      $("scriptText").value = s.text;
      $("scriptProduct").value = s.product_id || "";
      $("scriptEditHint").textContent = "正在编辑：" + s.title;
      $("scriptText").focus();
    } else if (act === "del") {
      if (!confirm("删除话术「" + s.title + "」？")) return;
      const j = await api("/api/scripts/delete", { id: s.id });
      SCRIPTS = j.scripts || [];
      if (editingScriptId === s.id) resetScriptEditor();
      renderScripts();
      toast("已删除话术");
    }
    setTimeout(poll, 150);
  } catch (e) { toast(e.message, "err", 4200); }
}

function resetScriptEditor() {
  editingScriptId = null;
  $("scriptTitle").value = "";
  $("scriptText").value = "";
  $("scriptProduct").value = "";
  $("scriptEditHint").textContent = "正在新建话术";
}

async function saveScript() {
  const text = $("scriptText").value.trim();
  if (!text) { toast("请先填写话术内容", "warn"); return; }
  try {
    const j = await api("/api/scripts/upsert", {
      id: editingScriptId || undefined,
      title: $("scriptTitle").value.trim(),
      category: $("scriptCategory").value,
      product_id: $("scriptProduct").value || null,
      text,
    });
    SCRIPTS = j.scripts || SCRIPTS;
    editingScriptId = j.script.id;
    $("scriptEditHint").textContent = "正在编辑：" + j.script.title;
    renderScripts();
    toast("话术已保存");
  } catch (e) { toast(e.message, "err", 4200); }
}

/* ------------------------------------------------------------------ danmaku */
const SIM_DANMAKU = [
  ["小明", "这个多少钱？"], ["阿花", "有优惠吗"], ["老李", "什么时候发货"], ["静静", "质量怎么样"],
  ["大鹏", "支持定制吗"], ["小雨", "售后怎么保障"], ["强子", "价格能再便宜点吗"], ["梅梅", "已拍，期待收货"],
  ["阿杰", "主播讲得很清楚"], ["婷婷", "有现货吗"], ["小周", "团购有优惠吗"], ["丽丽", "尺寸可以选吗"],
];
let simIdx = 0;

function renderDanmakuEntry(entry, hit) {
  const key = entry.time + "|" + entry.user + "|" + entry.text;
  if (danmakuSeen.has(key)) return;
  danmakuSeen.add(key);
  const feed = $("danmakuFeed");
  const empty = feed.querySelector(".dm-empty");
  if (empty) empty.remove();
  const div = document.createElement("div");
  div.className = "dm-item";
  div.innerHTML = `<b>${esc(entry.user)}</b>：${esc(entry.text)}` +
    (hit ? `<span class="dm-hit">已自动回复 · ${esc(hit)}</span>` : "");
  feed.appendChild(div);
  while (feed.children.length > 60) feed.removeChild(feed.firstChild);
  feed.scrollTop = feed.scrollHeight;
}

async function sendDanmaku(user, text, source) {
  try {
    const j = await api("/api/danmaku", { user, text, source: source || "manual", ...voiceBody() });
    const hit = j.matched && j.action !== "cooldown" ? j.matched.keyword : null;
    renderDanmakuEntry(j.entry, hit);
    if (hit) toast("弹幕命中「" + hit + "」，主播" + (j.action === "interrupt" ? "立即插播回复" : "将在当前句后回复"), "ok", 2400);
    setTimeout(poll, 150);
  } catch (e) { toast(e.message, "err", 4200); }
}

function setDanmakuSim(on) {
  clearInterval(danmakuSimTimer);
  danmakuSimTimer = null;
  if (!on) return;
  const tick = () => {
    const [user, text] = SIM_DANMAKU[simIdx % SIM_DANMAKU.length];
    simIdx += 1;
    sendDanmaku(user, text, "sim");
  };
  const speed = parseInt($("danmakuSimSpeed").value, 10) || 4;
  danmakuSimTimer = setInterval(tick, Math.max(900, 9000 - speed * 800));
}

function renderRules() {
  const box = $("ruleList");
  if (!RULES.length) {
    box.innerHTML = `<div class="list-empty">暂无自动回复规则，在下方新建一条</div>`;
  } else {
    box.innerHTML = RULES.map((r) => `
      <div class="list-item" data-id="${esc(r.id)}">
        <div class="li-head"><span class="li-title">关键词：${esc(r.keyword)}</span>
          <span class="li-tag ${r.enabled ? "teal" : "dim"}">${r.enabled ? "启用" : "停用"}</span></div>
        <div class="li-text">${esc(r.reply)}</div>
        <div class="li-actions">
          <button class="mini-act" data-act="edit">编辑</button>
          <button class="mini-act" data-act="toggle">${r.enabled ? "停用" : "启用"}</button>
          <button class="mini-act danger" data-act="del">删除</button>
        </div>
      </div>`).join("");
    box.querySelectorAll(".list-item").forEach((el) => {
      const r = RULES.find((x) => x.id === el.dataset.id);
      el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => ruleAction(r, b.dataset.act)));
    });
  }
  $("replyPolicyTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.policy === (RULE_SETTINGS.reply_policy || "queue")));
}

async function ruleAction(r, act) {
  if (!r) return;
  try {
    if (act === "edit") {
      editingRuleId = r.id;
      $("ruleKeyword").value = r.keyword;
      $("ruleReply").value = r.reply;
      $("ruleEnabled").checked = !!r.enabled;
      $("ruleEditHint").textContent = "正在编辑规则：" + r.keyword;
    } else if (act === "toggle") {
      const j = await api("/api/rules/upsert", { ...r, enabled: !r.enabled });
      RULES = j.rules || RULES; RULE_SETTINGS = j.settings || RULE_SETTINGS;
      renderRules();
    } else if (act === "del") {
      if (!confirm("删除规则「" + r.keyword + "」？")) return;
      const j = await api("/api/rules/delete", { id: r.id });
      RULES = j.rules || []; RULE_SETTINGS = j.settings || RULE_SETTINGS;
      renderRules();
      toast("已删除规则");
    }
  } catch (e) { toast(e.message, "err", 4200); }
}

async function saveRule() {
  const keyword = $("ruleKeyword").value.trim();
  const reply = $("ruleReply").value.trim();
  if (!keyword || !reply) { toast("关键词和回复话术都不能为空", "warn"); return; }
  try {
    const j = await api("/api/rules/upsert", {
      id: editingRuleId || undefined, keyword, reply, enabled: $("ruleEnabled").checked,
    });
    RULES = j.rules || RULES; RULE_SETTINGS = j.settings || RULE_SETTINGS;
    editingRuleId = j.rule.id;
    $("ruleEditHint").textContent = "正在编辑规则：" + j.rule.keyword;
    renderRules();
    toast("自动回复规则已保存");
  } catch (e) { toast(e.message, "err", 4200); }
}

/* ------------------------------------------------------------------ voices */
function avatarName(id) {
  const a = (CFG.avatars || []).find((x) => x.id === id);
  return a ? a.name : id;
}

function renderVoices() {
  const sel = $("ttsVoice");
  const cur = sel.value;
  sel.innerHTML = VOICES.map((v) =>
    `<option value="${esc(v.id)}">${esc(v.name)}${v.id === DEFAULT_VOICE_ID ? "（默认）" : ""}</option>`).join("");
  if (VOICES.some((v) => v.id === cur)) sel.value = cur;
  else if (DEFAULT_VOICE_ID) sel.value = DEFAULT_VOICE_ID;

  const box = $("voiceList");
  box.innerHTML = VOICES.map((v) => `
    <div class="list-item" data-id="${esc(v.id)}">
      <div class="li-head"><span class="li-title">${esc(v.name)}</span>
        ${v.id === DEFAULT_VOICE_ID ? `<span class="li-tag teal">默认</span>` : ""}
        ${v.avatar_id ? `<span class="li-tag">绑定 ${esc(avatarName(v.avatar_id))}</span>` : ""}
      </div>
      <div class="li-text">${esc(v.edge_voice)} · 语速 ${v.rate > 0 ? "+" : ""}${v.rate}% · 音调 ${v.pitch > 0 ? "+" : ""}${v.pitch}Hz · 音量 ${v.volume}%</div>
      <div class="li-actions">
        <button class="mini-act primary" data-act="use">使用</button>
        <button class="mini-act" data-act="preview">试听</button>
        <button class="mini-act" data-act="default">设为默认</button>
        <button class="mini-act" data-act="edit">编辑</button>
        <button class="mini-act danger" data-act="del">删除</button>
      </div>
    </div>`).join("");
  box.querySelectorAll(".list-item").forEach((el) => {
    const v = VOICES.find((x) => x.id === el.dataset.id);
    el.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => voiceAction(v, b.dataset.act)));
  });
  const def = VOICES.find((v) => v.id === DEFAULT_VOICE_ID);
  $("voiceHint").textContent = def ? "默认：" + def.name : "音色档案";
}

function fillVoiceEditor(v) {
  editingVoiceId = v ? v.id : null;
  $("voiceName").value = v ? v.name : "";
  $("voiceAvatar").value = v && v.avatar_id ? v.avatar_id : "";
  const inCatalog = v && VOICE_CATALOG.some((c) => c.edge === v.edge_voice);
  $("voiceEdgeSelect").value = inCatalog ? v.edge_voice : (VOICE_CATALOG[0] ? VOICE_CATALOG[0].edge : "");
  $("voiceEdgeCustom").value = v && !inCatalog ? v.edge_voice : "";
  $("voiceRate").value = v ? v.rate : 8;
  $("voicePitch").value = v ? v.pitch : 0;
  $("voiceVolume").value = v ? v.volume : 100;
  paintVoiceSliders();
  $("voiceEditHint").textContent = v ? "正在编辑：" + v.name : "正在新建档案";
}

function paintVoiceSliders() {
  const r = parseInt($("voiceRate").value, 10);
  $("voiceRateText").textContent = (r > 0 ? "+" : "") + r + "%";
  const p = parseInt($("voicePitch").value, 10);
  $("voicePitchText").textContent = (p > 0 ? "+" : "") + p + " Hz";
  $("voiceVolumeText").textContent = $("voiceVolume").value + "%";
}

function voiceEditorPayload() {
  return {
    id: editingVoiceId || undefined,
    name: $("voiceName").value.trim(),
    edge_voice: $("voiceEdgeCustom").value.trim() || $("voiceEdgeSelect").value,
    avatar_id: $("voiceAvatar").value || null,
    rate: parseInt($("voiceRate").value, 10),
    pitch: parseInt($("voicePitch").value, 10),
    volume: parseInt($("voiceVolume").value, 10),
  };
}

async function voiceAction(v, act) {
  if (!v) return;
  try {
    if (act === "use") {
      applyVoiceProfile(v, "已切换声音档案：" + v.name);
    } else if (act === "preview") {
      toast("正在合成试听…", "ok", 1600);
      await api("/api/voices/preview", { voice_id: v.id });
    } else if (act === "default") {
      const j = await api("/api/voices/default", { id: v.id });
      VOICES = j.voices || VOICES; DEFAULT_VOICE_ID = j.default_voice_id;
      renderVoices();
      toast("已设为默认声音：" + v.name);
    } else if (act === "edit") {
      fillVoiceEditor(v);
    } else if (act === "del") {
      if (!confirm("删除声音档案「" + v.name + "」？")) return;
      const j = await api("/api/voices/delete", { id: v.id });
      VOICES = j.voices || []; DEFAULT_VOICE_ID = j.default_voice_id;
      if (editingVoiceId === v.id) fillVoiceEditor(null);
      renderVoices();
      toast("已删除声音档案");
    }
  } catch (e) { toast(e.message, "err", 4500); }
}

async function saveVoice() {
  const payload = voiceEditorPayload();
  if (!payload.name) { toast("请填写档案名称", "warn"); return; }
  try {
    const j = await api("/api/voices/upsert", payload);
    VOICES = j.voices || VOICES; DEFAULT_VOICE_ID = j.default_voice_id;
    editingVoiceId = j.voice.id;
    $("voiceEditHint").textContent = "正在编辑：" + j.voice.name;
    renderVoices();
    toast("声音档案已保存");
  } catch (e) { toast(e.message, "err", 4500); }
}

/* ------------------------------------------------------------------ lip-sync */
const LS_FIELDS = [
  ["lsOffset", "offset_ms", (v) => (v > 0 ? "+" : "") + Math.round(v) + " ms"],
  ["lsAmplitude", "amplitude", (v) => Number(v).toFixed(2) + "×"],
  ["lsRound", "round_strength", (v) => Number(v).toFixed(2) + "×"],
  ["lsWidth", "mouth_width", (v) => Number(v).toFixed(2) + "×"],
  ["lsAttack", "attack_ms", (v) => Math.round(v) + " ms"],
  ["lsRelease", "release_ms", (v) => Math.round(v) + " ms"],
  ["lsClose", "close_threshold", (v) => Number(v).toFixed(2)],
];

function paintLipsync() {
  for (const [id, key, fmt] of LS_FIELDS) {
    $(id).value = LIPSYNC[key];
    $(id + "Text").textContent = fmt(LIPSYNC[key]);
  }
}

let lsTimer = null;
function onLipsyncInput() {
  for (const [id, key, fmt] of LS_FIELDS) {
    LIPSYNC[key] = parseFloat($(id).value);
    $(id + "Text").textContent = fmt(LIPSYNC[key]);
  }
  clearTimeout(lsTimer);
  lsTimer = setTimeout(async () => {
    try {
      const j = await api("/api/lipsync", { settings: LIPSYNC });
      LIPSYNC = j.settings || LIPSYNC;
    } catch (e) { toast(e.message, "err", 4000); }
  }, 160);
}

async function runCalibration() {
  const btn = $("btnCalibrate");
  const box = $("calibResult");
  btn.disabled = true;
  btn.textContent = "校准中…合成测试句并分析";
  box.hidden = false;
  box.className = "calib-result";
  box.textContent = "正在合成双唇音测试句、互相关对齐包络与逐词时间戳，并测量输出设备延迟…";
  try {
    const j = await api("/api/lipsync/calibrate", { ...voiceBody(), apply: true, play: true });
    const c = j.calibration || {};
    if (j.settings) { LIPSYNC = j.settings; paintLipsync(); }
    if (c.ok) {
      box.className = "calib-result" + (c.confidence < 0.32 ? " warn" : "");
      box.textContent = "校准完成：" + (c.explanation || "") +
        " 已自动写入音画偏移并复听测试句，请看口型与声音是否对齐；不对可手动拖动偏移微调。";
      toast("自动校准完成，音画偏移已更新为 " + Math.round(LIPSYNC.offset_ms) + " ms", "ok", 3600);
    } else {
      box.className = "calib-result warn";
      box.textContent = "自动校准未完成：" + (c.reason || "未知原因") + "。可先点「双唇音测试句」，再手动拖动音画偏移。";
    }
    if (j.status) applyStatus(j.status);
  } catch (e) {
    box.className = "calib-result warn";
    box.textContent = "自动校准失败：" + e.message;
  } finally {
    btn.disabled = false;
    btn.textContent = "一键自动校准";
  }
}

/* ------------------------------------------------------------------ init panels */
function initPanels() {
  SCRIPTS = CFG.scripts || [];
  SCRIPT_CATS = CFG.script_categories || SCRIPT_CATS;
  RULES = (CFG.danmaku && CFG.danmaku.rules) || [];
  RULE_SETTINGS = (CFG.danmaku && CFG.danmaku.settings) || RULE_SETTINGS;
  VOICES = (CFG.voices && CFG.voices.voices) || [];
  DEFAULT_VOICE_ID = CFG.voices ? CFG.voices.default_voice_id : null;
  VOICE_CATALOG = (CFG.voices && CFG.voices.catalog) || [];
  if (CFG.lipsync && CFG.lipsync.settings) LIPSYNC = CFG.lipsync.settings;
  if (CFG.lipsync && CFG.lipsync.calibration && CFG.lipsync.calibration.explanation) {
    const box = $("calibResult");
    box.hidden = false;
    box.textContent = "上次校准（" + (CFG.lipsync.calibration.time || "") + "）：" + CFG.lipsync.calibration.explanation;
  }

  $("scriptCatFilter").innerHTML = `<option value="">全部分类</option>` +
    SCRIPT_CATS.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  $("scriptCategory").innerHTML = SCRIPT_CATS.map((c) => `<option value="${esc(c)}">${esc(c)}</option>`).join("");
  $("voiceEdgeSelect").innerHTML = VOICE_CATALOG.map((c) =>
    `<option value="${esc(c.edge)}">${esc(c.label)}</option>`).join("");
  $("voiceAvatar").innerHTML = `<option value="">不绑定</option>` +
    (CFG.avatars || []).map((a) => `<option value="${esc(a.id)}">${esc(a.name)}</option>`).join("");

  renderScripts();
  renderRules();
  renderVoices();
  fillVoiceEditor(null);
  paintLipsync();
  paintTtsSliders();
  const def = VOICES.find((v) => v.id === DEFAULT_VOICE_ID);
  if (def) applyVoiceProfile(def);
  $("danmakuOverlayOn").checked = S.danmaku_overlay !== false;
  paintKeyColor();
  initProductsQueue();
  initNeural();

  /* bindings */
  $("scriptSearch").addEventListener("input", renderScripts);
  $("scriptCatFilter").addEventListener("change", renderScripts);
  $("btnScriptSave").addEventListener("click", saveScript);
  $("btnScriptNew").addEventListener("click", resetScriptEditor);
  $("btnQueueSkip").addEventListener("click", async () => {
    try { await api("/api/queue/skip", {}); setTimeout(poll, 150); } catch (e) { toast(e.message, "err"); }
  });
  $("btnQueueStop").addEventListener("click", async () => {
    try { await api("/api/queue/stop", {}); toast("播报队列已停止"); setTimeout(poll, 150); }
    catch (e) { toast(e.message, "err"); }
  });
  $("queueLoop").addEventListener("change", async () => {
    try {
      await api("/api/queue/add", { items: [], loop: $("queueLoop").checked });
      toast($("queueLoop").checked ? "循环连播已开启" : "循环连播已关闭", "ok", 2000);
    } catch (e) { toast(e.message, "err"); }
  });

  $("btnDanmakuSend").addEventListener("click", () => {
    const text = $("danmakuText").value.trim();
    if (!text) { toast("请先输入弹幕内容", "warn"); return; }
    $("danmakuText").value = "";
    sendDanmaku($("danmakuUser").value.trim() || "观众", text, "manual");
  });
  $("danmakuText").addEventListener("keydown", (e) => { if (e.key === "Enter") $("btnDanmakuSend").click(); });
  $("danmakuSimOn").addEventListener("change", () => setDanmakuSim($("danmakuSimOn").checked));
  $("danmakuSimSpeed").addEventListener("input", () => {
    $("danmakuSimSpeedText").textContent = $("danmakuSimSpeed").value;
    if ($("danmakuSimOn").checked) setDanmakuSim(true);
  });
  $("danmakuOverlayOn").addEventListener("change", async () => {
    const on = $("danmakuOverlayOn").checked;
    S.danmaku_overlay = on;
    try { await api("/api/state", { danmaku_overlay: on }); toast(on ? "弹幕将叠加到直播画面" : "弹幕不再叠加到画面"); }
    catch (e) { toast(e.message, "err"); }
  });
  $("replyPolicyTabs").querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
    try {
      const j = await api("/api/rules/settings", { reply_policy: b.dataset.policy });
      RULE_SETTINGS = j.settings || RULE_SETTINGS;
      renderRules();
      toast(b.dataset.policy === "interrupt" ? "命中关键词将立即插播回复" : "命中关键词将在当前句后回复");
    } catch (e) { toast(e.message, "err"); }
  }));
  $("btnRuleSave").addEventListener("click", saveRule);
  $("btnRuleNew").addEventListener("click", () => {
    editingRuleId = null;
    $("ruleKeyword").value = ""; $("ruleReply").value = ""; $("ruleEnabled").checked = true;
    $("ruleEditHint").textContent = "正在新建规则";
  });

  $("btnVoiceSave").addEventListener("click", saveVoice);
  $("btnVoiceNew").addEventListener("click", () => fillVoiceEditor(null));
  $("btnVoicePreview").addEventListener("click", async () => {
    const p = voiceEditorPayload();
    try {
      toast("正在合成试听…", "ok", 1600);
      await api("/api/voices/preview", { voice: p.edge_voice, rate: p.rate, pitch: p.pitch, volume: p.volume });
    } catch (e) { toast(e.message, "err", 4500); }
  });
  ["voiceRate", "voicePitch", "voiceVolume"].forEach((id) =>
    $(id).addEventListener("input", paintVoiceSliders));
  $("ttsVoice").addEventListener("change", () => {
    const v = VOICES.find((x) => x.id === $("ttsVoice").value);
    if (v) applyVoiceProfile(v);
  });
  $("ttsVolume").addEventListener("input", paintTtsSliders);

  for (const [id] of LS_FIELDS) $(id).addEventListener("input", onLipsyncInput);
  $("btnCalibrate").addEventListener("click", runCalibration);
  $("btnBilabialTest").addEventListener("click", async () => {
    try {
      toast("播放双唇音测试句：看「爸、妈、买、包」的闭口是否对齐", "ok", 3200);
      await api("/api/lipsync/test", voiceBody());
      setTimeout(poll, 150);
    } catch (e) { toast(e.message, "err", 4500); }
  });
  $("btnLipsyncReset").addEventListener("click", async () => {
    try {
      const j = await api("/api/lipsync", { settings: { offset_ms: 60, amplitude: 1, attack_ms: 18, release_ms: 70, close_threshold: 0.06, round_strength: 1, mouth_width: 1, drive_mode: "text" } });
      LIPSYNC = j.settings || LIPSYNC;
      paintLipsync();
      paintDriveMode();
      toast("口型同步参数已恢复默认（文字驱动，偏移 +60ms）");
    } catch (e) { toast(e.message, "err"); }
  });

  /* transparent background extras */
  $("btnBgTransparent").addEventListener("click", async () => {
    if (S.bg_transparent) { await resetBg(); }
    else { await setBgTransparent(); }
    paintKeyColor();
  });
  $("keyColorTabs").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => setKeyColor(b.dataset.key)));
  $("bgKeyColor").addEventListener("input", (e) => setKeyColor(e.target.value.toUpperCase(), true));
}

function paintKeyColor() {
  const key = (S.bg_key_color || "#00FF00").toUpperCase();
  $("keyColorTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.key === key));
  if (document.activeElement !== $("bgKeyColor")) $("bgKeyColor").value = key.toLowerCase();
  $("btnBgTransparent").textContent = S.bg_transparent ? "退出透明背景" : "切换透明背景";
}

let keyColorTimer = null;
async function setKeyColor(hex, debounce) {
  S.bg_key_color = hex;
  paintKeyColor();
  const send = async () => {
    try {
      const j = await api("/api/state", { bg_key_color: hex });
      S = Object.assign(S, j.state);
      paintKeyColor();
      if (S.bg_transparent) toast("抠像色已切换为 " + hex + "，虚拟摄像头输出随之更新", "ok", 2600);
    } catch (e) { toast(e.message, "err"); }
  };
  clearTimeout(keyColorTimer);
  if (debounce) keyColorTimer = setTimeout(send, 160);
  else await send();
}

/* status extras: queue hint + danmaku sync + device latency */
function applyStatusExtras(st) {
  const q = st.queue || {};
  QUEUE = q;
  if (st.products) {
    const sig = JSON.stringify(st.products);
    if (sig !== applyStatusExtras._prodSig) {
      applyStatusExtras._prodSig = sig;
      PRODUCTS = st.products.products || PRODUCTS;
      CURRENT_PRODUCT_ID = st.products.current_product_id;
      PRODUCT_SETTINGS = st.products.settings || PRODUCT_SETTINGS;
      renderProducts();
    }
  }
  renderQueue();
  renderSpokenText(st.driver || {});
  const pending = (q.pending || []).length;
  const cur = q.current;
  $("queueHint").textContent = q.paused ? "队列已暂停"
    : q.busy ? "正在合成下一句…"
    : cur ? ("播报中：" + (cur.title || cur.label || "话术") + (pending ? " · 待播 " + pending + " 条" : "") + (q.loop ? " · 循环" : ""))
    : pending ? ("待播 " + pending + " 条") : "队列空闲";
  for (const entry of st.danmaku_recent || []) renderDanmakuEntry(entry, null);
  const d = st.driver || {};
  if (d.device_latency_ms) {
    $("lipsyncHint").textContent = "设备延迟 " + Math.round(d.device_latency_ms) + "ms 已补偿";
  }
  maybePollNeural();
}


/* ==========================================================================
   v1.5.0: 在播产品 / 话术队列 / 文字驱动高亮
   ========================================================================== */
let PRODUCTS = [];
let CURRENT_PRODUCT_ID = null;
let PRODUCT_SETTINGS = { switch_policy: "finish_current" };
let editingProductId = null;
let QUEUE = { pending: [], held: [], current: null, next: null, paused: false, loop: false };
let lastQueueSig = "";
let lastSpokenSig = "";

function productName(pid) {
  if (!pid) return "通用话术";
  const p = PRODUCTS.find((x) => x.id === pid);
  return p ? p.name : "已绑定产品";
}
function currentProduct() {
  return PRODUCTS.find((x) => x.id === CURRENT_PRODUCT_ID) || null;
}

function renderProducts() {
  const box = $("productList");
  if (!PRODUCTS.length) {
    box.innerHTML = `<div class="list-empty">还没有产品，在下方新建一个并设为在播</div>`;
  } else {
    box.innerHTML = PRODUCTS.map((p) => `
    <div class="list-item" data-id="${esc(p.id)}">
      <div class="li-head"><span class="li-title">${esc(p.name)}</span>
        ${p.id === CURRENT_PRODUCT_ID ? `<span class="li-tag product">在播中</span>` : ""}
        <span class="li-tag">${p.on_sale === false ? "已下架" : "上架中"}</span></div>
      <div class="li-text">${esc([p.price, p.points, p.subtitle].filter(Boolean).join(" · "))}</div>
      <div class="li-actions">
        <button class="mini-act primary" data-act="onair" ${p.id === CURRENT_PRODUCT_ID ? "disabled" : ""}>设为在播</button>
        <button class="mini-act" data-act="edit">编辑</button>
        <button class="mini-act danger" data-act="del">删除</button>
      </div>
    </div>`).join("");
    box.querySelectorAll(".list-item").forEach((el) => {
      const p = PRODUCTS.find((x) => x.id === el.dataset.id);
      el.querySelectorAll("button").forEach((b) =>
        b.addEventListener("click", () => productAction(p, b.dataset.act)));
    });
  }
  $("switchPolicyTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.policy === PRODUCT_SETTINGS.switch_policy));
  const sel = $("scriptProduct");
  const keep = sel.value;
  sel.innerHTML = `<option value="">通用话术（不绑定产品）</option>` +
    PRODUCTS.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("");
  sel.value = keep;
  renderMatchBanner();
  renderScripts();
}

function renderMatchBanner() {
  const cur = currentProduct();
  const curItem = QUEUE.current;
  const banner = $("matchBanner");
  let text = "当前在播产品：" + (cur ? cur.name : "未设置（仅通用话术可播）");
  if (curItem) {
    text += " ↔ 当前话术：" + (curItem.title || curItem.label || "话术") +
      "（" + productName(curItem.product_id) + "）";
  }
  if (QUEUE.match_warning) {
    banner.className = "match-banner warn";
    banner.textContent = "⚠ 产品与话术不匹配：" + QUEUE.match_warning;
  } else {
    banner.className = "match-banner";
    banner.textContent = text + (curItem ? " · 匹配 ✓" : "");
  }
  $("productHint").textContent = cur ? ("在播：" + cur.name) : "未设置在播产品";
}

async function productAction(p, act) {
  if (!p) return;
  try {
    if (act === "onair") {
      const j = await api("/api/products/onair", { id: p.id });
      PRODUCTS = j.products || PRODUCTS;
      CURRENT_PRODUCT_ID = j.current_product_id;
      if (j.state) { S = Object.assign(S, j.state); fillOverlayFields(); }
      renderProducts();
      toast("已切换在播产品：" + p.name + "，画面包装与队列已同步" +
        (j.interrupted ? "（不匹配话术已中断挂起）" : ""), "ok", 3200);
    } else if (act === "edit") {
      editingProductId = p.id;
      $("productName").value = p.name || "";
      $("productPrice").value = p.price || "";
      $("productPoints").value = p.points || "";
      $("productSubtitle").value = p.subtitle || "";
      $("productOnSale").checked = p.on_sale !== false;
      $("productEditHint").textContent = "正在编辑：" + p.name;
    } else if (act === "del") {
      if (!confirm("删除产品「" + p.name + "」？绑定它的话术将变为挂起状态。")) return;
      const j = await api("/api/products/delete", { id: p.id });
      PRODUCTS = j.products || [];
      CURRENT_PRODUCT_ID = j.current_product_id;
      renderProducts();
      toast("已删除产品");
    }
    setTimeout(poll, 150);
  } catch (e) { toast(e.message, "err", 4200); }
}

async function saveProduct() {
  const name = $("productName").value.trim();
  if (!name) { toast("请先填写产品名称", "warn"); return; }
  try {
    const j = await api("/api/products/upsert", {
      id: editingProductId || undefined, name,
      price: $("productPrice").value.trim(),
      points: $("productPoints").value.trim(),
      subtitle: $("productSubtitle").value.trim(),
      on_sale: $("productOnSale").checked,
    });
    PRODUCTS = j.products || PRODUCTS;
    CURRENT_PRODUCT_ID = j.current_product_id;
    editingProductId = j.product.id;
    $("productEditHint").textContent = "正在编辑：" + j.product.name;
    renderProducts();
    toast("产品已保存");
    setTimeout(poll, 150);
  } catch (e) { toast(e.message, "err", 4200); }
}

function queueItemHtml(item, held) {
  return `<div class="queue-item${held ? " held" : ""}" data-id="${esc(item.id || "")}" ${held ? "" : `draggable="true"`}>
    <span>${held ? "⏸" : "▶"}</span>
    <span class="q-title">${esc(item.title || item.label || "话术")} <small>· ${esc(productName(item.product_id))}</small>
      ${held && item.held_reason ? `<div class="q-reason">${esc(item.held_reason)}</div>` : ""}</span>
    ${held ? "" : `<button class="mini-act" data-qact="up" title="上移">↑</button>
    <button class="mini-act" data-qact="down" title="下移">↓</button>`}
    <button class="mini-act danger" data-qact="remove">移除</button>
  </div>`;
}

function renderQueue() {
  const sig = JSON.stringify([QUEUE.pending, QUEUE.held, QUEUE.current,
    QUEUE.paused, QUEUE.loop, QUEUE.match_warning, CURRENT_PRODUCT_ID]);
  if (sig === lastQueueSig) return;
  lastQueueSig = sig;
  const cur = QUEUE.current, nxt = QUEUE.next;
  $("queueNow").textContent =
    "当前播报：" + (cur ? (cur.title || cur.label || "话术") : "—") +
    " · 下一条：" + (nxt ? (nxt.title || nxt.label || "话术") : "—") +
    (QUEUE.paused ? " · 已暂停" : "") + (QUEUE.loop ? " · 循环" : "") +
    ((QUEUE.held || []).length ? " · 挂起 " + QUEUE.held.length + " 条" : "");
  $("btnQueuePause").textContent = QUEUE.paused ? "继续队列" : "暂停队列";
  if (document.activeElement !== $("queueLoop")) $("queueLoop").checked = !!QUEUE.loop;
  const box = $("queueList");
  const items = [...(QUEUE.pending || []).map((i) => queueItemHtml(i, false)),
                 ...(QUEUE.held || []).map((i) => queueItemHtml(i, true))];
  box.innerHTML = items.length ? items.join("") :
    `<div class="list-empty">队列为空，从上方话术点「加入队列」</div>`;
  box.querySelectorAll(".queue-item").forEach((el) => {
    const id = el.dataset.id;
    el.querySelectorAll("button").forEach((b) => b.addEventListener("click", async () => {
      try {
        if (b.dataset.qact === "remove") await api("/api/queue/remove", { id });
        else await api("/api/queue/reorder",
          { id, direction: b.dataset.qact === "up" ? -1 : 1 });
        lastQueueSig = "";
        setTimeout(poll, 120);
      } catch (e) { toast(e.message, "err"); }
    }));
    el.addEventListener("dragstart", (e) => {
      e.dataTransfer.setData("text/plain", id);
    });
    el.addEventListener("dragover", (e) => e.preventDefault());
    el.addEventListener("drop", async (e) => {
      e.preventDefault();
      const dragId = e.dataTransfer.getData("text/plain");
      const idx = (QUEUE.pending || []).findIndex((i) => i.id === id);
      if (!dragId || idx < 0) return;
      try {
        await api("/api/queue/reorder", { id: dragId, to_index: idx });
        lastQueueSig = "";
        setTimeout(poll, 120);
      } catch (err) { toast(err.message, "err"); }
    });
  });
  renderMatchBanner();
}

function renderSpokenText(d) {
  const box = $("spokenText");
  const badge = $("driveModeBadge");
  const mode = d.drive_mode || "";
  if (mode === "text") {
    badge.textContent = "文字驱动" + (d.text_estimated ? "（时间估算）" : "");
    badge.className = "drive-badge";
  } else if (mode === "audio") {
    badge.textContent = "音频驱动回退";
    badge.className = "drive-badge fallback";
    badge.title = d.drive_fallback_reason || "";
  }
  const text = d.text || "";
  if (!text || d.mode !== "audio") {
    box.hidden = true;
    lastSpokenSig = "";
    return;
  }
  const idx = Number(d.char_index);
  const sig = text + "|" + idx;
  if (sig === lastSpokenSig) return;
  lastSpokenSig = sig;
  box.hidden = false;
  box.innerHTML = [...text].map((ch, i) =>
    i < idx ? `<span class="done">${esc(ch)}</span>`
      : i === idx ? `<span class="cur">${esc(ch)}</span>` : esc(ch)).join("");
}

function initProductsQueue() {
  PRODUCTS = (CFG.products && CFG.products.products) || [];
  CURRENT_PRODUCT_ID = CFG.products ? CFG.products.current_product_id : null;
  PRODUCT_SETTINGS = (CFG.products && CFG.products.settings) || PRODUCT_SETTINGS;
  if (CFG.queue) QUEUE = CFG.queue;
  renderProducts();
  renderQueue();
  $("btnProductSave").addEventListener("click", saveProduct);
  $("btnProductNew").addEventListener("click", () => {
    editingProductId = null;
    ["productName", "productPrice", "productPoints", "productSubtitle"]
      .forEach((id) => { $(id).value = ""; });
    $("productOnSale").checked = true;
    $("productEditHint").textContent = "正在新建产品";
  });
  $("switchPolicyTabs").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", async () => {
      try {
        const j = await api("/api/products/settings", { switch_policy: b.dataset.policy });
        PRODUCT_SETTINGS = j.settings || PRODUCT_SETTINGS;
        renderProducts();
        toast(b.dataset.policy === "interrupt"
          ? "切换产品时将立即中断不匹配话术" : "切换产品时将播完当前句再切换");
      } catch (e) { toast(e.message, "err"); }
    }));
  $("btnQueuePause").addEventListener("click", async () => {
    try {
      await api("/api/queue/pause", { paused: !QUEUE.paused });
      lastQueueSig = "";
      setTimeout(poll, 120);
    } catch (e) { toast(e.message, "err"); }
  });
  $("btnQueueClear").addEventListener("click", async () => {
    try {
      await api("/api/queue/clear", {});
      lastQueueSig = "";
      toast("队列已清空（当前句播完即停）");
      setTimeout(poll, 120);
    } catch (e) { toast(e.message, "err"); }
  });
  $("driveModeTabs").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", async () => {
      LIPSYNC.drive_mode = b.dataset.drive;
      paintDriveMode();
      try {
        const j = await api("/api/lipsync", { settings: LIPSYNC });
        LIPSYNC = j.settings || LIPSYNC;
        paintDriveMode();
        toast(LIPSYNC.drive_mode === "text"
          ? "已切换为文字驱动：口型由播报文字决定"
          : "已切换为音频驱动：口型由声音能量决定");
      } catch (e) { toast(e.message, "err"); }
    }));
  paintDriveMode();
}

function paintDriveMode() {
  const mode = LIPSYNC.drive_mode || "text";
  $("driveModeTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.drive === mode));
}

/* ==========================================================================
   v1.7.0: 神经口型引擎（MuseTalk 1.5 本地可选引擎）
   后端契约：
     GET  /api/neural/status   -> {settings, probe, job, engine, test, download_bytes}
     POST /api/neural/settings {mode, batch_size, start_buffer_frames, mirror}
     POST /api/neural/install|download{mirror}|cancel|test|prepare {}
   轮询复用现有 500ms status 循环节流触发，不另开高频定时器。
   ========================================================================== */
let NEURAL = null;               // latest /api/neural/status payload
let neuralBusy = false;          // a POST action is in flight (防重复点击)
let neuralFetching = false;      // a status GET is in flight
let neuralLastPollAt = 0;
let neuralSettingsTimer = null;
let neuralActionError = "";
let neuralLastLog = "";
const NEURAL_JOB_LABEL = { install: "安装依赖", download: "下载模型", test: "试播验证", prepare: "形象预计算" };

function neuralPayload(j) {
  if (!j || typeof j !== "object") return null;
  if (j.settings || j.probe || j.job || j.engine) return j;
  if (j.neural && typeof j.neural === "object") return j.neural;
  if (j.status && typeof j.status === "object" &&
      (j.status.settings || j.status.probe || j.status.job)) return j.status;
  return null;
}

function neuralJobRunning() {
  const job = NEURAL && NEURAL.job;
  return !!job && (job.state === "running" || job.state === "cancelling");
}

function fmtNum(v, digits) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(digits == null ? 1 : digits) : "—";
}

async function fetchNeuralStatus(force) {
  if (neuralFetching || !alive) return;
  neuralFetching = true;
  neuralLastPollAt = Date.now();
  try {
    const j = await api("/api/neural/status");
    const payload = neuralPayload(j);
    if (!payload) throw new Error("后端返回的神经引擎状态格式无法识别");
    NEURAL = payload;
    renderNeural();
  } catch (e) {
    renderNeuralError(e.message);
  } finally {
    neuralFetching = false;
    if (force) renderNeuralButtons();
  }
}

/* 节流轮询：任务运行中 1s、神经引擎相关模式 2s、纯精灵待机 8s */
function maybePollNeural() {
  if (!alive || document.hidden || neuralFetching) return;
  const now = Date.now();
  const mode = NEURAL && NEURAL.settings ? NEURAL.settings.mode : "auto";
  const active = NEURAL && NEURAL.engine && NEURAL.engine.active_engine === "neural";
  const interval = neuralJobRunning() ? 1000 : (active || mode !== "sprite" ? 2000 : 8000);
  if (now - neuralLastPollAt >= interval) fetchNeuralStatus(false);
}

function renderNeuralError(msg) {
  const badge = $("neuralEngineBadge");
  if (!badge) return;
  if (!NEURAL) {
    badge.className = "neural-badge disabled";
    badge.textContent = "接口不可用";
    const box = $("neuralEngineStatus");
    box.className = "neural-engine-status err";
    box.textContent = "神经引擎状态读取失败：" + msg + "。精灵文字驱动不受影响，可继续直播；请确认云镜服务为 v1.7.0 后点「重新检测」。";
    $("neuralProbeState").textContent = "探测失败";
    $("neuralProbe").innerHTML =
      `<div class="list-empty">暂时读不到环境探测结果</div>`;
  }
  renderNeuralButtons();
}

function neuralProbeItems(p) {
  const missing = Array.isArray(p.missing_files) ? p.missing_files : [];
  const corrupt = Array.isArray(p.corrupt_files) ? p.corrupt_files : [];
  const vram = Number(p.vram_gb);
  const disk = Number(p.disk_free_gb);
  return [
    { label: "显卡", level: p.gpu_name ? "ok" : "bad",
      value: p.gpu_name || "未检测到 NVIDIA 显卡，神经引擎不可用" },
    { label: "显存", level: !Number.isFinite(vram) || vram <= 0 ? "bad" : vram >= 7.5 ? "ok" : vram >= 6 ? "warn" : "bad",
      value: Number.isFinite(vram) && vram > 0 ? fmtNum(vram) + " GB（按 8GB 设计）" : "未知（建议 8GB 及以上）" },
    { label: "驱动", level: p.driver ? "ok" : "warn",
      value: p.driver ? String(p.driver) : "未读到驱动版本，请确认已装 NVIDIA 驱动" },
    { label: "磁盘可用", level: !Number.isFinite(disk) ? "warn" : disk >= 15 ? "ok" : disk >= 11 ? "warn" : "bad",
      value: Number.isFinite(disk) ? fmtNum(disk) + " GB（建议预留 15GB）" : "未知（建议预留 15GB）" },
    { label: "ffmpeg", level: p.ffmpeg ? "ok" : "bad",
      value: p.ffmpeg ? "已就绪" : "未找到，请安装并加入 PATH" },
    { label: "Python 3.10", level: p.python310 ? "ok" : p.python310 == null ? "warn" : "bad",
      value: p.python310 ? "已就绪（独立环境专用）"
        : p.python310 == null ? "未知（探测未完成）" : "未找到，请先安装 Python 3.10（64 位）" },
    { label: "依赖环境 venv", level: p.venv_ready ? "ok" : "warn",
      value: p.venv_ready ? "已安装" : "未安装，点下方「一键安装依赖」" },
    { label: "模型权重", level: corrupt.length ? "bad" : p.models_ready ? "ok" : "warn",
      value: corrupt.length ? corrupt.length + " 个文件损坏，需重新下载"
        : p.models_ready ? "已就绪（约 4.39GB）"
        : missing.length ? "缺 " + missing.length + " 个文件，点下方下载"
        : "未下载（约 4.39GB）" },
  ];
}

function renderNeural() {
  if (!NEURAL) return;
  const s = NEURAL.settings || {};
  const p = NEURAL.probe || {};
  const job = NEURAL.job || {};
  const eng = NEURAL.engine || {};

  /* 模式 / 镜像 / 滑杆 */
  $("neuralModeTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.mode === (s.mode || "auto")));
  $("neuralMirrorTabs").querySelectorAll("button").forEach((b) =>
    b.classList.toggle("active", b.dataset.mirror === (s.mirror || "hf-mirror")));
  const batch = $("neuralBatch"), buffer = $("neuralBuffer");
  if (document.activeElement !== batch && s.batch_size != null) batch.value = s.batch_size;
  if (document.activeElement !== buffer && s.start_buffer_frames != null) buffer.value = s.start_buffer_frames;
  $("neuralBatchText").textContent = batch.value;
  $("neuralBufferText").textContent = buffer.value + " 帧";

  /* 当前引擎徽标与回退原因 */
  const badge = $("neuralEngineBadge");
  const box = $("neuralEngineStatus");
  const isNeural = eng.active_engine === "neural";
  if (eng.session_disabled) {
    badge.className = "neural-badge disabled";
    badge.textContent = "本场已禁用神经";
  } else if (isNeural) {
    badge.className = "neural-badge neural";
    badge.textContent = "神经口型运行中";
  } else {
    badge.className = "neural-badge sprite";
    badge.textContent = "精灵文字驱动";
  }
  let statusText = "当前引擎：" + (isNeural ? "神经网络口型（MuseTalk 本地）" : "精灵文字驱动");
  if (eng.buffered_frames != null) statusText += " · 预渲染缓冲 " + eng.buffered_frames + " 帧";
  if (isNeural || s.mode !== "sprite") {
    statusText += eng.can_start_audio ? " · 缓冲达标，可起播" : " · 缓冲未达标，起播前等待预渲染";
  }
  if (eng.session_disabled) {
    statusText += "。连续失败保护已触发：本场直播禁用神经引擎并使用精灵口型，避免反复抖动；排查后重启软件再试。";
  }
  if (eng.fallback_reason) statusText += "。回退原因：" + eng.fallback_reason;
  box.textContent = statusText;
  box.className = "neural-engine-status " +
    (eng.session_disabled ? "err" : isNeural ? "ok" : eng.fallback_reason ? "warn" : "");

  /* 环境探测 */
  const stateLabel = { ready: "环境就绪", ok: "环境就绪", partial: "部分就绪，按下方提示补齐",
    not_ready: "尚未就绪，按下方步骤安装", unavailable: "本机不满足神经引擎条件",
    probing: "探测中…", failed: "探测失败，见下方原因" };
  $("neuralProbeState").textContent = stateLabel[p.state] || (p.state ? "状态：" + p.state : "等待探测");
  $("neuralProbe").innerHTML = neuralProbeItems(p).map((it) =>
    `<div class="neural-probe-item ${it.level}"><i></i><div><b>${esc(it.label)}</b><small>${esc(it.value)}</small></div></div>`).join("");
  const reasons = Array.isArray(p.reasons) ? p.reasons.filter(Boolean) : [];
  const missing = Array.isArray(p.missing_files) ? p.missing_files : [];
  const corrupt = Array.isArray(p.corrupt_files) ? p.corrupt_files : [];
  const reasonBox = $("neuralProbeReasons");
  const reasonParts = reasons.map((r) => esc(r));
  if (corrupt.length) reasonParts.push("损坏文件：" + corrupt.map((f) => `<code>${esc(f)}</code>`).join("、"));
  else if (missing.length && !p.models_ready) {
    reasonParts.push("待下载文件：" + missing.slice(0, 6).map((f) => `<code>${esc(f)}</code>`).join("、") +
      (missing.length > 6 ? " 等共 " + missing.length + " 个" : ""));
  }
  reasonBox.hidden = !reasonParts.length;
  reasonBox.innerHTML = reasonParts.join("<br>");

  /* 下载量 */
  /* download_bytes 为权重总字节数（约 4.39GB），下载进度看下方任务进度条 */
  const dl = Number(NEURAL.download_bytes) || 0;
  $("neuralDownloadInfo").textContent = dl > 0
    ? "模型权重总计约 " + (dl / 1e9).toFixed(2) + " GB" + (p.models_ready ? " · 已就绪" : "")
    : (p.models_ready ? "权重已就绪" : "");

  renderNeuralJob(job);
  renderNeuralTest(NEURAL.test);
  renderNeuralButtons();
  updateGlobalProgress();
}

function renderNeuralJob(job) {
  const wrap = $("neuralJob");
  const hasJob = job && job.kind && job.state && job.state !== "idle";
  if (!hasJob && !neuralActionError) { wrap.hidden = true; return; }
  wrap.hidden = false;
  const label = NEURAL_JOB_LABEL[job.kind] || job.kind || "任务";
  const stateLabel = { running: "进行中", cancelling: "正在取消…", done: "已完成",
    failed: "失败", cancelled: "已取消" };
  $("neuralJobText").textContent = hasJob
    ? label + " · " + (stateLabel[job.state] || job.state) + (job.message ? "：" + job.message : "")
    : "操作未启动";
  const progress = Math.max(0, Math.min(1, Number(job.progress) || 0));
  const bar = $("neuralProgressBar");
  const indeterminate = job.state === "running" && progress <= 0;
  bar.classList.toggle("indeterminate", indeterminate);
  bar.style.width = indeterminate ? "" : (progress * 100).toFixed(1) + "%";
  $("neuralJobPct").textContent = hasJob && !indeterminate ? Math.round(progress * 100) + "%" : "";
  const errText = neuralActionError || (job.state === "failed" ? job.error : "") || "";
  const errBox = $("neuralJobError");
  errBox.hidden = !errText;
  errBox.textContent = errText ? "错误：" + errText : "";
  const tail = Array.isArray(job.log_tail) ? job.log_tail.slice(-10) : [];
  const log = $("neuralLog");
  const logText = tail.join("\n");
  log.hidden = !logText;
  if (logText !== neuralLastLog) {
    neuralLastLog = logText;
    log.textContent = logText;
    log.scrollTop = log.scrollHeight;
  }
  updateGlobalProgress();
}

function renderNeuralTest(test) {
  const box = $("neuralTestResult");
  if (!test) { box.hidden = true; box.innerHTML = ""; return; }
  box.hidden = false;
  if (test.ok === false) {
    box.innerHTML = `<p>试播失败：${esc(test.error || test.reason || "未知错误")}</p>`;
    return;
  }
  const fps = Number(test.fps), vram = Number(test.vram_mb), first = Number(test.first_frame_ms);
  const skipped = Number(test.skipped_silent) || 0;
  const activeFps = Number(test.active_fps);
  const realtime = test.realtime === true || (Number.isFinite(fps) && fps >= 25);
  const parts = [];
  const addMs = (label, val) => {
    const n = Number(val);
    if (Number.isFinite(n) && n > 0) parts.push(`${label} ${Math.round(n)} ms`);
  };
  addMs("音频特征", test.audio_ms);
  addMs("UNet", test.unet_ms);
  addMs("VAE", test.vae_ms);
  addMs("CPU 融合", test.post_ms);
  const breakdown = parts.length ? `<p>耗时拆解：${parts.join(" · ")}${Number.isFinite(Number(test.elapsed_ms)) ? `（整句 ${Math.round(Number(test.elapsed_ms))} ms）` : ""}</p>` : "";
  box.innerHTML = `
    <div class="neural-test-grid">
      <div><b>${Number.isFinite(fps) ? fmtNum(fps) : "—"}</b><span>推理帧率 fps</span></div>
      <div><b>${Number.isFinite(vram) ? fmtNum(vram / 1024, 2) + " GB" : "—"}</b><span>显存占用</span></div>
      <div><b>${Number.isFinite(first) ? Math.round(first) + " ms" : "—"}</b><span>首帧延迟</span></div>
    </div>
    ${skipped > 0 ? `<p>静音跳过：${skipped} 帧直接复用待机帧${Number.isFinite(activeFps) && activeFps > 0 ? `；有效语音帧率 ${fmtNum(activeFps)} fps` : ""}</p>` : ""}
    ${breakdown}
    ${test.recommendation ? `<p>档位建议：${esc(test.recommendation)}</p>` : ""}
    <p>${realtime
      ? `实时达标：平均 ${Number.isFinite(fps) ? fmtNum(fps) : "—"} fps ≥ 25 fps 实时线；有效语音帧率 ${Number.isFinite(activeFps) && activeFps > 0 ? fmtNum(activeFps) + " fps" : "—"}。`
      : "未达 25fps 实时线：靠起播缓冲吸收波动，持续不足会自动回退精灵口型；可尝试调大推理批次或关闭其他占显存程序。"}</p>`;
}

function renderNeuralButtons() {
  if (!$("btnNeuralInstall")) return;
  const p = (NEURAL && NEURAL.probe) || {};
  const job = (NEURAL && NEURAL.job) || {};
  const running = neuralJobRunning();
  const busy = neuralBusy || running;
  const ready = !!p.venv_ready && !!p.models_ready;

  const installBtn = $("btnNeuralInstall");
  installBtn.disabled = busy || neuralFetching && !NEURAL;
  installBtn.textContent = neuralBusy && job.kind === "install" ? "正在启动…"
    : p.venv_ready ? "重新安装依赖" : "一键安装依赖";
  const downloadBtn = $("btnNeuralDownload");
  downloadBtn.disabled = busy;
  downloadBtn.textContent = p.models_ready ? "重新校验 / 下载模型" : "一键下载模型（约 4.39GB）";
  const prepareBtn = $("btnNeuralPrepare");
  prepareBtn.disabled = busy || !ready;
  prepareBtn.title = ready ? "为当前形象预计算神经口型数据" : "需先完成依赖安装与模型下载";
  const testBtn = $("btnNeuralTest");
  testBtn.disabled = busy || !ready;
  testBtn.title = ready ? "试播并测量帧率 / 显存 / 首帧延迟" : "需先完成依赖安装与模型下载";

  const cancelBtn = $("btnNeuralCancel");
  cancelBtn.hidden = !running;
  cancelBtn.disabled = neuralBusy || job.state === "cancelling";
  cancelBtn.textContent = job.state === "cancelling" ? "正在取消…" : "取消当前任务";
  const retryBtn = $("btnNeuralRetry");
  const canRetry = !running && (job.state === "failed" || job.state === "cancelled") &&
    !!NEURAL_JOB_LABEL[job.kind];
  retryBtn.hidden = !canRetry;
  retryBtn.disabled = neuralBusy;
  if (canRetry) retryBtn.textContent = "重试" + NEURAL_JOB_LABEL[job.kind];

  const refreshBtn = $("btnNeuralRefresh");
  refreshBtn.disabled = neuralFetching;
  refreshBtn.textContent = neuralFetching ? "检测中…" : "重新检测";
  $("neuralMirrorTabs").querySelectorAll("button").forEach((b) => {
    b.disabled = busy && job.kind === "download";
  });
}

async function postNeuralSettings(partial, note) {
  const cur = (NEURAL && NEURAL.settings) || {};
  const next = {
    mode: partial.mode || cur.mode || "auto",
    batch_size: partial.batch_size != null ? partial.batch_size
      : (cur.batch_size != null ? cur.batch_size : parseInt($("neuralBatch").value, 10)),
    start_buffer_frames: partial.start_buffer_frames != null ? partial.start_buffer_frames
      : (cur.start_buffer_frames != null ? cur.start_buffer_frames : parseInt($("neuralBuffer").value, 10)),
    mirror: partial.mirror || cur.mirror || "hf-mirror",
  };
  if (NEURAL) { NEURAL.settings = next; renderNeural(); }
  try {
    const j = await api("/api/neural/settings", next);
    const payload = neuralPayload(j);
    if (payload) { NEURAL = payload; renderNeural(); }
    else if (j.settings) { if (NEURAL) NEURAL.settings = j.settings; renderNeural(); }
    else fetchNeuralStatus(false);
    if (note) toast(note, "ok", 2400);
  } catch (e) {
    toast("神经引擎设置保存失败：" + e.message, "err", 4500);
    fetchNeuralStatus(false);
  }
}

async function runNeuralAction(kind) {
  if (neuralBusy || neuralJobRunning()) return;
  const endpoints = {
    install: ["/api/neural/install", {}],
    download: ["/api/neural/download",
      { mirror: (NEURAL && NEURAL.settings && NEURAL.settings.mirror) || "hf-mirror" }],
    prepare: ["/api/neural/prepare", {}],
    test: ["/api/neural/test", {}],
    cancel: ["/api/neural/cancel", {}],
  };
  const target = endpoints[kind];
  if (!target) return;
  neuralBusy = true;
  neuralActionError = "";
  renderNeuralButtons();
  try {
    const j = await api(target[0], target[1]);
    const payload = neuralPayload(j);
    if (payload) { NEURAL = payload; renderNeural(); }
    toast(kind === "cancel" ? "已请求取消，等待当前步骤收尾"
      : NEURAL_JOB_LABEL[kind] + "已启动，可在下方看进度与日志", "ok", 2800);
  } catch (e) {
    neuralActionError = e.message;
    toast((NEURAL_JOB_LABEL[kind] || "操作") + "启动失败：" + e.message, "err", 5200);
    if (NEURAL) renderNeuralJob(NEURAL.job || {});
    else renderNeuralError(e.message);
  } finally {
    neuralBusy = false;
    renderNeuralButtons();
    neuralLastPollAt = 0;
    fetchNeuralStatus(false);
  }
}

function initNeural() {
  if (!$("neuralBlock")) return;
  $("neuralModeTabs").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => {
      const mode = b.dataset.mode;
      const label = { auto: "自动（神经可用则用，异常回退精灵）",
        neural: "神经网络口型", sprite: "精灵文字驱动" }[mode];
      postNeuralSettings({ mode }, "引擎模式已切换为：" + label);
    }));
  $("neuralMirrorTabs").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () =>
      postNeuralSettings({ mirror: b.dataset.mirror },
        b.dataset.mirror === "hf-mirror" ? "下载源已切换为国内镜像" : "下载源已切换为官方源")));
  const onSlider = () => {
    $("neuralBatchText").textContent = $("neuralBatch").value;
    $("neuralBufferText").textContent = $("neuralBuffer").value + " 帧";
    clearTimeout(neuralSettingsTimer);
    neuralSettingsTimer = setTimeout(() => postNeuralSettings({
      batch_size: parseInt($("neuralBatch").value, 10),
      start_buffer_frames: parseInt($("neuralBuffer").value, 10),
    }), 350);
  };
  $("neuralBatch").addEventListener("input", onSlider);
  $("neuralBuffer").addEventListener("input", onSlider);
  $("btnNeuralInstall").addEventListener("click", () => runNeuralAction("install"));
  $("btnNeuralDownload").addEventListener("click", () => runNeuralAction("download"));
  $("btnNeuralPrepare").addEventListener("click", () => runNeuralAction("prepare"));
  $("btnNeuralTest").addEventListener("click", () => runNeuralAction("test"));
  $("btnNeuralCancel").addEventListener("click", () => runNeuralAction("cancel"));
  $("btnNeuralRetry").addEventListener("click", () => {
    const kind = NEURAL && NEURAL.job && NEURAL.job.kind;
    if (kind) runNeuralAction(kind);
  });
  $("btnNeuralRefresh").addEventListener("click", () => fetchNeuralStatus(true));
  renderNeuralButtons();
  fetchNeuralStatus(false);
}
