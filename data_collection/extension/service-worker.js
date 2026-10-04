importScripts("shared.js");

const {
  clearCollectionInState,
  forgetVideoInState,
  importKnownIntoState,
  normalizeState,
  recordVideoInState
} = globalThis.ChallengeCollector;
const DEFAULT_STATE = { collectionMode: false, videos: [], knownVideoIds: [] };
let storageQueue = Promise.resolve();

chrome.runtime.onInstalled.addListener(() => {
  enqueueStorageWork(migrateStorage);
});

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  let operation;
  if (message?.type === "record-video") operation = () => recordVideo(message.video);
  else if (message?.type === "import-known-video-ids") {
    operation = () => importKnownVideoIds(message.videoIds);
  } else if (message?.type === "clear-collection") operation = clearCollection;
  else if (message?.type === "forget-video") operation = () => forgetVideo(message.video);
  else return false;

  enqueueStorageWork(operation)
    .then(sendResponse)
    .catch((error) => sendResponse({ ok: false, error: error.message }));
  return true;
});

function enqueueStorageWork(operation) {
  storageQueue = storageQueue.catch(() => undefined).then(operation);
  return storageQueue;
}

async function migrateStorage() {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  const migrated = normalizeState(state);
  await chrome.storage.local.set(migrated);
  return { ok: true, knownCount: migrated.knownVideoIds.length };
}

async function recordVideo(candidate) {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  const result = recordVideoInState(state, candidate);
  await chrome.storage.local.set(result.state);
  return { ok: true, added: result.added, knownAdded: result.knownAdded, count: result.state.videos.length };
}

async function importKnownVideoIds(candidates) {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  const result = importKnownIntoState(state, candidates);
  await chrome.storage.local.set(result.state);
  return {
    ok: true,
    found: result.found,
    imported: result.imported,
    alreadyKnown: result.alreadyKnown,
    knownCount: result.state.knownVideoIds.length
  };
}

async function clearCollection() {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  await chrome.storage.local.set(clearCollectionInState(state));
  return { ok: true };
}

async function forgetVideo(candidate) {
  const state = await chrome.storage.local.get(DEFAULT_STATE);
  const result = forgetVideoInState(state, candidate);
  await chrome.storage.local.set(result.state);
  return { ok: true, removed: result.removed, videoId: result.videoId };
}
