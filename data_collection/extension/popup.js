const {
  forgetVideoInState,
  importKnownIntoState,
  normalizeState,
  parseKnownVideoIds
} = globalThis.ChallengeCollector;
const DEFAULT_STATE = { collectionMode: false, videos: [], knownVideoIds: [] };
const elements = {
  mode: document.querySelector("#mode"), modeLabel: document.querySelector("#mode-label"),
  count: document.querySelector("#count"), knownCount: document.querySelector("#known-count"),
  empty: document.querySelector("#empty"),
  videos: document.querySelector("#videos"), exportText: document.querySelector("#export-text"),
  importKnown: document.querySelector("#import-known"), knownFile: document.querySelector("#known-file"),
  forgetVideo: document.querySelector("#forget-video"),
  clear: document.querySelector("#clear"),
  status: document.querySelector("#status")
};
let videos = [];
let knownVideoIds = [];
let clearArmed = false;
let clearTimer;

async function loadState() {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  const migrated = normalizeState(state);
  videos = migrated.videos;
  knownVideoIds = migrated.knownVideoIds;
  elements.mode.checked = migrated.collectionMode;
  if (JSON.stringify(state.knownVideoIds || []) !== JSON.stringify(migrated.knownVideoIds)) {
    await chrome.storage.local.set({ knownVideoIds: migrated.knownVideoIds });
  }
  render();
}

function render() {
  const enabled = elements.mode.checked;
  elements.modeLabel.textContent = `Collection mode is ${enabled ? "ON" : "OFF"}`;
  elements.modeLabel.className = enabled ? "mode-on" : "mode-off";
  elements.count.textContent = `${videos.length} ${videos.length === 1 ? "video" : "videos"} collected`;
  elements.knownCount.textContent = `${knownVideoIds.length} known ${knownVideoIds.length === 1 ? "video" : "videos"}`;
  elements.empty.hidden = videos.length > 0;
  elements.exportText.disabled = videos.length === 0;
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

function setStatus(message, duration = 2200) {
  elements.status.textContent = message;
  window.setTimeout(() => {
    if (elements.status.textContent === message) elements.status.textContent = "";
  }, duration);
}

elements.mode.addEventListener("change", async () => {
  await chrome.storage.local.set({ collectionMode: elements.mode.checked });
  render();
});

elements.exportText.addEventListener("click", async () => {
  if (typeof window.showSaveFilePicker !== "function") {
    setStatus("Save As is not supported by this browser.");
    return;
  }

  try {
    const handle = await window.showSaveFilePicker({
      suggestedName: `collected-youtube-urls-${new Date().toISOString().slice(0, 10)}.txt`,
      types: [{
        description: "Text files",
        accept: { "text/plain": [".txt"] }
      }]
    });
    const writable = await handle.createWritable();
    await writable.write(`${videos.map((video) => video.url).join("\n")}\n`);
    await writable.close();
    setStatus("Text export saved.");
  } catch (error) {
    if (error?.name !== "AbortError") setStatus("Text export could not be saved.");
  }
});

elements.importKnown.addEventListener("click", () => elements.knownFile.click());

elements.knownFile.addEventListener("change", async () => {
  const file = elements.knownFile.files?.[0];
  elements.knownFile.value = "";
  if (!file) return;
  try {
    const videoIds = parseKnownVideoIds(await file.text());
    let result;
    try {
      result = await chrome.runtime.sendMessage({ type: "import-known-video-ids", videoIds });
      if (!result?.ok) throw new Error(result?.error || "background import failed");
    } catch {
      const state = await chrome.storage.local.get(DEFAULT_STATE);
      result = importKnownIntoState(state, videoIds);
      await chrome.storage.local.set({ knownVideoIds: result.state.knownVideoIds });
    }
    setStatus(
      `${result.found} IDs found · ${result.imported} newly imported · ${result.alreadyKnown} already known`,
      6000
    );
  } catch (error) {
    setStatus(`Known-video import failed: ${error?.message || "unknown error"}`, 7000);
  }
});

elements.forgetVideo.addEventListener("click", async () => {
  const candidate = window.prompt("Enter the YouTube URL or video ID to forget:");
  if (candidate === null) return;
  let result;
  try {
    result = await chrome.runtime.sendMessage({ type: "forget-video", video: candidate });
    if (!result?.ok) throw new Error(result?.error || "background update failed");
  } catch {
    try {
      const state = await chrome.storage.local.get(DEFAULT_STATE);
      result = forgetVideoInState(state, candidate);
      await chrome.storage.local.set({
        videos: result.state.videos,
        knownVideoIds: result.state.knownVideoIds
      });
    } catch (error) {
      setStatus(`Video could not be forgotten: ${error?.message || "unknown error"}`, 6000);
      return;
    }
  }
  setStatus(result.removed ? `Forgot ${result.videoId}.` : "That video was not found.", 5000);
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
  try {
    const result = await chrome.runtime.sendMessage({ type: "clear-collection" });
    if (!result?.ok) throw new Error(result?.error || "background clear failed");
  } catch {
    try {
      await chrome.storage.local.set({ videos: [] });
    } catch {
      setStatus("Collection could not be cleared.");
      return;
    }
  }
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
  if (changes.knownVideoIds) knownVideoIds = changes.knownVideoIds.newValue || [];
  if (changes.collectionMode) elements.mode.checked = Boolean(changes.collectionMode.newValue);
  render();
});

loadState();
