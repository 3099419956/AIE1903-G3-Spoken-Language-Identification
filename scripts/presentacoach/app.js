const config = window.PRESENTACOACH_CONFIG || {
  mockMode: true,
  apiBaseUrl: "",
  lidEndpoint: "/api/predict",
  sampleAudioEndpoint: "/sample-audio/eng",
  coachEndpoint: "",
};
const i18n = window.PresentaCoachI18n;
const t = (text) => i18n?.t(text) || text;

const screenTitles = {
  home: "练习工作台",
  studio: "新建练习",
  processing: "分析中",
  confirm: "确认转写",
  editor: "修改讲稿",
  report: "练习报告",
  history: "练习记录",
};

const screens = [...document.querySelectorAll(".screen")];
const navItems = [...document.querySelectorAll(".nav-item")];
const pageTitle = document.querySelector("#page-title");
const toast = document.querySelector("#toast");
const fileInput = document.querySelector("#audio-input");
const fileLabel = document.querySelector("#file-label");
const dropZone = document.querySelector("#drop-zone");
const practiceForm = document.querySelector("#practice-form");
const apiStatus = document.querySelector("#api-status");

let toastTimer;
let processingTimer;
let currentScreen = "home";
let selectedAudio = null;

const params = new URLSearchParams(window.location.search);
if (params.get("live") === "1") config.mockMode = false;

function showToast(message) {
  window.clearTimeout(toastTimer);
  toast.textContent = t(message);
  toast.classList.add("is-visible");
  toastTimer = window.setTimeout(() => toast.classList.remove("is-visible"), 3000);
}

function goToScreen(name, { autoAdvance = true } = {}) {
  const next = document.querySelector(`#screen-${name}`);
  if (!next) return;
  currentScreen = name;

  screens.forEach((screen) => screen.classList.toggle("is-active", screen === next));
  navItems.forEach((item) => {
    const target = item.dataset.go;
    item.classList.toggle(
      "is-active",
      target === name ||
        (target === "studio" && ["processing", "confirm", "editor"].includes(name)) ||
        (target === "report" && name === "report"),
    );
  });

  pageTitle.textContent = t(screenTitles[name] || "PresentaCoach");
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (name === "processing" && autoAdvance) {
    window.clearTimeout(processingTimer);
    processingTimer = window.setTimeout(() => goToScreen("confirm"), 3200);
  }
}

document.addEventListener("click", (event) => {
  const target = event.target.closest("[data-go]");
  if (!target) return;
  goToScreen(target.dataset.go);
});

document.querySelectorAll(".segmented button").forEach((button) => {
  button.addEventListener("click", () => {
    button.parentElement.querySelectorAll("button").forEach((item) => {
      item.classList.toggle("is-active", item === button);
    });
  showToast(
      button.textContent === "原稿"
        ? t("演示版保留原稿视图，正式版会在这里显示逐句对照。")
        : t("已切换到修改稿。"),
    );
  });
});

function updateSelectedFile(file) {
  selectedAudio = file || null;
  if (!file) {
    fileLabel.textContent = "还没有选择音频";
    return;
  }
  const size = file.size ? ` · ${(file.size / 1024 / 1024).toFixed(1)} MB` : "";
  fileLabel.textContent = `${file.name}${size}`;
  showToast("音频已就绪，可以开始分析。");
}

fileInput?.addEventListener("change", () => {
  updateSelectedFile(fileInput.files?.[0]);
});

["dragenter", "dragover"].forEach((type) => {
  dropZone?.addEventListener(type, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
});

["dragleave", "drop"].forEach((type) => {
  dropZone?.addEventListener(type, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
});

dropZone?.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  updateSelectedFile(file);
});

document.querySelector("#sample-button")?.addEventListener("click", async () => {
  if (config.mockMode) {
    selectedAudio = null;
    fileLabel.textContent = "sample_accessible_design.wav · 01:07";
    showToast("已载入示例音频。");
    return;
  }

  try {
    const base = config.apiBaseUrl.replace(/\/$/, "");
    const response = await fetch(`${base}${config.sampleAudioEndpoint}`);
    if (!response.ok) throw new Error("Sample audio is unavailable.");
    const blob = await response.blob();
    blob.name = "team_sample.wav";
    updateSelectedFile(blob);
    showToast("已载入示例音频。");
  } catch (error) {
    showToast(error.message || "Could not load the sample audio.");
  }
});

document.querySelector("#record-button")?.addEventListener("click", () => {
  showToast("正式版将调用浏览器录音；当前前端演示使用示例音频。");
});

practiceForm?.addEventListener("submit", async (event) => {
  event.preventDefault();

  if (config.mockMode) {
    goToScreen("processing");
    return;
  }

  try {
    const startedAt = Date.now();
    apiStatus.textContent = t("正在连接 Audio-LLM");
    goToScreen("processing", { autoAdvance: false });
    await requestAnalysis();
    apiStatus.textContent = t("Audio-LLM 已连接");
    const remaining = Math.max(0, 1800 - (Date.now() - startedAt));
    await new Promise((resolve) => setTimeout(resolve, remaining));
    goToScreen("confirm");
  } catch (error) {
    apiStatus.textContent = t("连接失败 · 请检查后端");
    goToScreen("studio");
    showToast(error.message || "Audio-LLM 请求失败。");
  }
});

async function requestAnalysis() {
  const file = selectedAudio || fileInput?.files?.[0];
  if (!file) throw new Error("请先选择一段练习音频。");

  const form = new FormData();
  form.append("audio", file);
  form.append("topic", document.querySelector("#topic-input")?.value || "");
  form.append("audience", document.querySelector("#audience-input")?.value || "");
  form.append("duration", document.querySelector("#duration-input")?.value || "");
  form.append("outline", document.querySelector("#outline-input")?.value || "");
  form.append("source", `presentacoach upload: ${file.name || "recording"}`);

  const base = config.apiBaseUrl.replace(/\/$/, "");
  const response = await fetch(`${base}${config.lidEndpoint}`, {
    method: "POST",
    body: form,
  });

  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.error || "音频分析请求失败。");
  }
  const lid = await response.json();

  if (!config.coachEndpoint) return { lid };

  const coachResponse = await fetch(`${base}${config.coachEndpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      lid,
      topic: form.get("topic"),
      audience: form.get("audience"),
      duration: form.get("duration"),
      outline: form.get("outline"),
    }),
  });
  if (!coachResponse.ok) {
    const payload = await coachResponse.json().catch(() => ({}));
    throw new Error(payload.error || "讲稿分析请求失败。");
  }
  return { lid, coach: await coachResponse.json() };
}

if (config.mockMode) {
  apiStatus.textContent = t("演示模式 · 使用缓存结果");
} else {
  apiStatus.textContent = t("Audio-LLM 已连接");
}

document.addEventListener("presentacoach:localechange", () => {
  pageTitle.textContent = t(screenTitles[currentScreen] || "PresentaCoach");
  apiStatus.textContent = config.mockMode
    ? t("演示模式 · 使用缓存结果")
    : t("Audio-LLM 已连接");
});

const initialScreen = new URLSearchParams(window.location.search).get("screen");
if (initialScreen && screenTitles[initialScreen]) {
  goToScreen(initialScreen);
}
