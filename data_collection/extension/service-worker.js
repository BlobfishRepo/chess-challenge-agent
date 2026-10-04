const DEFAULT_STATE = { collectionMode: false, videos: [] };
let recordQueue = Promise.resolve();

chrome.runtime.onInstalled.addListener(async () => {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  await chrome.storage.local.set(state);
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== "record-video") return false;
  // Serialize writes so simultaneous navigation in multiple tabs cannot create
  // duplicate records through overlapping read/modify/write operations.
  recordQueue = recordQueue
    .catch(() => undefined)
    .then(() => recordVideo(message.video));
  recordQueue
    .then(sendResponse)
    .catch((error) => sendResponse({ added: false, error: error.message }));
  return true;
});

async function recordVideo(candidate) {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  if (!state.collectionMode || !isValidVideo(candidate)) return { added: false };

  const videos = Array.isArray(state.videos) ? state.videos : [];
  const existingIndex = videos.findIndex((video) => video.videoId === candidate.videoId);
  if (existingIndex !== -1) {
    if (candidate.title && videos[existingIndex].title !== candidate.title) {
      videos[existingIndex] = { ...videos[existingIndex], title: candidate.title };
      await chrome.storage.local.set({ videos });
    }
    return { added: false };
  }

  const video = {
    videoId: candidate.videoId,
    url: `https://www.youtube.com/watch?v=${candidate.videoId}`,
    collectedAt: new Date().toISOString()
  };
  if (candidate.title) video.title = candidate.title;
  videos.push(video);
  await chrome.storage.local.set({ videos });
  return { added: true, count: videos.length };
}

function isValidVideo(video) {
  return Boolean(video && typeof video.videoId === "string" && /^[A-Za-z0-9_-]{6,20}$/.test(video.videoId));
}
