const DEFAULT_STATE = { collectionMode: false, videos: [] };
const elements = {
  mode: document.querySelector("#mode"), modeLabel: document.querySelector("#mode-label"),
  count: document.querySelector("#count"), empty: document.querySelector("#empty"),
  videos: document.querySelector("#videos"), copy: document.querySelector("#copy"),
  exportText: document.querySelector("#export-text"), export: document.querySelector("#export"),
  clear: document.querySelector("#clear"),
  status: document.querySelector("#status")
};
let videos = [];
let clearArmed = false;
let clearTimer;

async function loadState() {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  videos = Array.isArray(state.videos) ? state.videos : [];
  elements.mode.checked = Boolean(state.collectionMode);
  render();
}

function render() {
  const enabled = elements.mode.checked;
  elements.modeLabel.textContent = `Collection mode is ${enabled ? "ON" : "OFF"}`;
  elements.modeLabel.className = enabled ? "mode-on" : "mode-off";
  elements.count.textContent = `${videos.length} ${videos.length === 1 ? "video" : "videos"} collected`;
  elements.empty.hidden = videos.length > 0;
  elements.copy.disabled = videos.length === 0;
  elements.exportText.disabled = videos.length === 0;
  elements.export.disabled = videos.length === 0;
  elements.clear.disabled = videos.length === 0;
  elements.videos.replaceChildren(...videos.map((video) => {
    const item = document.createElement("li");
    const link = document.createElement("a");
    const id = document.createElement("small");
    link.href = video.url;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = video.title || video.url;
    link.title = video.url;
    id.textContent = video.videoId;
    item.append(link, id);
    return item;
  }));
}

function setStatus(message) {
  elements.status.textContent = message;
  window.setTimeout(() => {
    if (elements.status.textContent === message) elements.status.textContent = "";
  }, 2200);
}

elements.mode.addEventListener("change", async () => {
  await chrome.storage.local.set({ collectionMode: elements.mode.checked });
  render();
});

elements.copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(videos.map((video) => video.url).join("\n"));
    setStatus("URLs copied to clipboard.");
  } catch { setStatus("Could not access the clipboard."); }
});

elements.exportText.addEventListener("click", () => {
  const blob = new Blob([`${videos.map((video) => video.url).join("\n")}\n`], {
    type: "text/plain"
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `collected-youtube-urls-${new Date().toISOString().slice(0, 10)}.txt`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  setStatus("Text export created.");
});

elements.export.addEventListener("click", () => {
  const exportVideos = videos.map((video) => ({ ...video, status: video.status || "pending" }));
  const payload = {
    schemaVersion: 1,
    source: "Chess Simp",
    exportedAt: new Date().toISOString(),
    videos: exportVideos
  };
  const blob = new Blob([`${JSON.stringify(payload, null, 2)}\n`], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "sources.json";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  setStatus("JSON export created.");
});

elements.clear.addEventListener("click", async () => {
  if (!clearArmed) {
    clearArmed = true;
    elements.clear.textContent = "Click again to confirm clear";
    elements.clear.classList.add("confirm");
    clearTimer = window.setTimeout(disarmClear, 4000);
    return;
  }
  clearTimeout(clearTimer);
  await chrome.storage.local.set({ videos: [] });
  videos = [];
  disarmClear();
  render();
  setStatus("Collection cleared.");
});

function disarmClear() {
  clearArmed = false;
  elements.clear.textContent = "Clear Collection";
  elements.clear.classList.remove("confirm");
}

chrome.storage.onChanged.addListener((changes, area) => {
  if (area !== "local") return;
  if (changes.videos) videos = changes.videos.newValue || [];
  if (changes.collectionMode) elements.mode.checked = Boolean(changes.collectionMode.newValue);
  render();
});

loadState();
