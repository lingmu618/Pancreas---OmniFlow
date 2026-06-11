import { Niivue } from "https://unpkg.com/@niivue/niivue@0.55.0/dist/index.js";

const viewerConfig = window.VIEWER_CONFIG || {};
const ctUrlRaw = viewerConfig.ctUrl;
const labelUrlRaw = viewerConfig.labelUrl;
const ctNiiname = viewerConfig.ctFilename;
const labelNiiname = viewerConfig.labelFilename;

const opacitySlider = document.getElementById("labelOpacity");
const opacityVal = document.getElementById("opacityVal");

let niivueBlobUrls = [];

function toSamePageOriginUrl(urlStr) {
  if (!urlStr) return urlStr;
  const u = new URL(urlStr, window.location.href);
  u.protocol = window.location.protocol;
  u.hostname = window.location.hostname;
  u.port = window.location.port;
  return u.href;
}

function revokeNiivueBlobUrls() {
  niivueBlobUrls.forEach((h) => {
    try {
      URL.revokeObjectURL(h);
    } catch (_) {}
  });
  niivueBlobUrls = [];
}

async function fetchNiftiAsBlobUrl(absUrl, dbgName) {
  const r = await fetch(absUrl, { credentials: "same-origin", cache: "no-cache", mode: "same-origin" });
  if (!r.ok) {
    const t = await r.text().catch(() => "");
    throw new Error(`${dbgName} HTTP ${r.status} ${t.slice(0, 80)}`);
  }
  const buf = await r.arrayBuffer();
  const gz = /\.nii\.gz$/i.test(absUrl);
  const blob = new Blob([buf], { type: gz ? "application/gzip" : "application/octet-stream" });
  const ou = URL.createObjectURL(blob);
  niivueBlobUrls.push(ou);
  return ou;
}

const nv = new Niivue({
  show3Dcrosshair: true,
  isRadiologicalConvention: false,
  fetchOptions: { credentials: "include", mode: "same-origin", cache: "no-cache" }
});
nv.attachToCanvas(document.getElementById("gl"));

const windowPresets = {
  abdomen: { center: 50, width: 400 },
  lung: { center: -600, width: 1500 },
  bone: { center: 300, width: 1500 },
  brain: { center: 40, width: 80 }
};

const sliceTypeMap = {
  mosaic: "sliceTypeMultiplanar",
  axial: "sliceTypeAxial",
  coronal: "sliceTypeCoronal",
  sagittal: "sliceTypeSagittal",
  render: "sliceTypeRender"
};

function activeButton(selector, key, value) {
  document.querySelectorAll(selector).forEach((btn) => {
    btn.classList.toggle("active", btn.dataset[key] === value);
  });
}

function refreshVolume() {
  if (typeof nv.updateGLVolume === "function") {
    nv.updateGLVolume();
  }
  if (typeof nv.drawScene === "function") {
    nv.drawScene();
  }
}

function setWindowPreset(preset) {
  const config = windowPresets[preset];
  const ct = nv.volumes?.[0];
  if (!config || !ct) return;
  ct.cal_min = config.center - config.width / 2;
  ct.cal_max = config.center + config.width / 2;
  refreshVolume();
  activeButton(".ww-btn", "preset", preset);
}

function setLabelOpacity(value) {
  opacityVal.textContent = Number(value).toFixed(2);
  const label = nv.volumes?.[1];
  if (!label) return;
  label.opacity = Number(value);
  refreshVolume();
}

function setView(view) {
  const key = sliceTypeMap[view];
  if (!key) return;
  const sliceType = nv[key];
  if (typeof sliceType === "number") {
    nv.setSliceType(sliceType);
  }
  activeButton(".view-btn", "view", view);
}

async function initViewer() {
  revokeNiivueBlobUrls();
  const ctAbs = toSamePageOriginUrl(ctUrlRaw);
  const labelAbs = labelUrlRaw ? toSamePageOriginUrl(labelUrlRaw) : null;

  const ctBlobUrl = await fetchNiftiAsBlobUrl(ctAbs, "CT");
  let labelBlobUrl = null;
  if (labelAbs) labelBlobUrl = await fetchNiftiAsBlobUrl(labelAbs, "Label");

  const volumeList = [
    { url: ctBlobUrl, name: ctNiiname || "ct.nii.gz", colorMap: "gray", opacity: 1, visible: true }
  ];
  if (labelBlobUrl) {
    volumeList.push({
      url: labelBlobUrl,
      name: labelNiiname || "label.nii.gz",
      colorMap: "red",
      opacity: Number(opacitySlider.value),
      visible: true
    });
  } else {
    opacitySlider.disabled = true;
    opacityVal.textContent = "N/A";
  }

  await nv.loadVolumes(volumeList);
  requestAnimationFrame(() => {
    if (typeof nv.resizeListener === "function") nv.resizeListener();
  });
  setWindowPreset("abdomen");
  setView("mosaic");
}

opacitySlider.addEventListener("input", (e) => setLabelOpacity(e.target.value));
document.querySelectorAll(".ww-btn").forEach((btn) => {
  btn.addEventListener("click", () => setWindowPreset(btn.dataset.preset));
});
document.querySelectorAll(".view-btn").forEach((btn) => {
  btn.addEventListener("click", () => setView(btn.dataset.view));
});

initViewer().catch((err) => {
  console.error("Niivue 初始化失败:", err);
  alert("影像加载失败，请检查 CT/Label 文件是否可下载。");
});
