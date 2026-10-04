(function (root, factory) {
  const api = factory();
  root.ChallengeCollector = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const VIDEO_ID_PATTERN = /^[A-Za-z0-9_-]{11}$/;
  const CARD_SELECTOR = 'a[href*="/watch"]';
  const CARD_CONTAINER_SELECTOR = [
    "ytd-rich-item-renderer",
    "ytd-rich-grid-media",
    "ytd-video-renderer",
    "ytd-grid-video-renderer",
    "ytd-compact-video-renderer",
    "yt-lockup-view-model"
  ].join(",");
  const THUMBNAIL_SELECTOR = [
    "a#thumbnail",
    "ytd-thumbnail",
    "yt-thumbnail-view-model",
    "a.yt-lockup-view-model__content-image",
    'a[href*="/watch"]:has(img)'
  ].join(",");
  const MARK_CLASS = "challenge-collector-known-video";
  const BADGE_CLASS = "challenge-collector-known-badge";

  function extractVideoId(value, baseUrl = "https://www.youtube.com") {
    if (typeof value !== "string") return null;
    const candidate = value.trim();
    if (VIDEO_ID_PATTERN.test(candidate)) return candidate;

    let url;
    try {
      url = new URL(candidate, baseUrl);
    } catch {
      return null;
    }
    const host = url.hostname.toLowerCase();
    let videoId = null;
    if (["youtube.com", "www.youtube.com", "m.youtube.com"].includes(host)) {
      if (url.pathname === "/watch") videoId = url.searchParams.get("v");
    } else if (host === "youtu.be") {
      videoId = url.pathname.split("/").filter(Boolean)[0] || null;
    }
    return typeof videoId === "string" && VIDEO_ID_PATTERN.test(videoId) ? videoId : null;
  }

  function parseKnownVideoIds(text) {
    if (typeof text !== "string") return [];
    const ids = [];
    const seen = new Set();
    const urlPattern = /https?:\/\/[^\s<>"']+/gi;
    const remaining = text.split("");
    for (const match of text.matchAll(urlPattern)) {
      const value = match[0].replace(/[.,;:!?\)\]\}]+$/, "");
      const videoId = extractVideoId(value);
      if (videoId && !seen.has(videoId)) {
        seen.add(videoId);
        ids.push(videoId);
      }
      for (let index = match.index; index < match.index + match[0].length; index += 1) {
        remaining[index] = " ";
      }
    }
    const rawIdPattern = /(?:^|[^A-Za-z0-9_-])([A-Za-z0-9_-]{11})(?=$|[^A-Za-z0-9_-])/gm;
    for (const match of remaining.join("").matchAll(rawIdPattern)) {
      const videoId = extractVideoId(match[1]);
      if (videoId && !seen.has(videoId)) {
        seen.add(videoId);
        ids.push(videoId);
      }
    }
    return ids;
  }

  function canonicalUrl(videoId) {
    return `https://www.youtube.com/watch?v=${videoId}`;
  }

  function mergeKnownVideoIds(existingIds, videos) {
    const merged = [];
    const seen = new Set();
    const candidates = [
      ...(Array.isArray(existingIds) ? existingIds : []),
      ...(Array.isArray(videos) ? videos.map((video) => video?.videoId) : [])
    ];
    for (const candidate of candidates) {
      const videoId = extractVideoId(candidate);
      if (videoId && !seen.has(videoId)) {
        seen.add(videoId);
        merged.push(videoId);
      }
    }
    return merged;
  }

  function normalizeState(state) {
    const videos = Array.isArray(state?.videos) ? state.videos.map((video) => ({ ...video })) : [];
    return {
      collectionMode: Boolean(state?.collectionMode),
      videos,
      knownVideoIds: mergeKnownVideoIds(state?.knownVideoIds, videos)
    };
  }

  function recordVideoInState(state, candidate, collectedAt = new Date().toISOString()) {
    const next = normalizeState(state);
    const videoId = extractVideoId(candidate?.videoId);
    if (!next.collectionMode || !videoId || videoId !== candidate.videoId) {
      return { state: next, added: false, knownAdded: false };
    }

    const knownAdded = !next.knownVideoIds.includes(videoId);
    if (knownAdded) next.knownVideoIds.push(videoId);
    const existingIndex = next.videos.findIndex((video) => video.videoId === videoId);
    let added = false;
    if (existingIndex === -1) {
      const video = { videoId, url: canonicalUrl(videoId), collectedAt };
      if (candidate.title) video.title = candidate.title;
      next.videos.push(video);
      added = true;
    } else if (candidate.title) {
      next.videos[existingIndex].title = candidate.title;
    }
    return { state: next, added, knownAdded };
  }

  function importKnownIntoState(state, candidates) {
    const next = normalizeState(state);
    const foundIds = mergeKnownVideoIds(candidates, []);
    const known = new Set(next.knownVideoIds);
    let imported = 0;
    for (const videoId of foundIds) {
      if (!known.has(videoId)) {
        known.add(videoId);
        next.knownVideoIds.push(videoId);
        imported += 1;
      }
    }
    return {
      state: next,
      found: foundIds.length,
      imported,
      alreadyKnown: foundIds.length - imported
    };
  }

  function clearCollectionInState(state) {
    const next = normalizeState(state);
    next.videos = [];
    return next;
  }

  function forgetVideoInState(state, candidate) {
    const next = normalizeState(state);
    const videoId = extractVideoId(candidate);
    if (!videoId) return { state: next, removed: false, videoId: null };
    const knownCount = next.knownVideoIds.length;
    const videoCount = next.videos.length;
    next.knownVideoIds = next.knownVideoIds.filter((id) => id !== videoId);
    next.videos = next.videos.filter((video) => video.videoId !== videoId);
    return {
      state: next,
      removed: knownCount !== next.knownVideoIds.length || videoCount !== next.videos.length,
      videoId
    };
  }

  function findThumbnailTarget(anchor) {
    if (!anchor) return null;
    if (anchor.matches?.(THUMBNAIL_SELECTOR) || anchor.querySelector?.("img")) return anchor;
    const card = anchor.closest?.(CARD_CONTAINER_SELECTOR);
    return card?.querySelector?.(THUMBNAIL_SELECTOR) || null;
  }

  function markKnownVideoCards(rootNode, knownVideoIds) {
    const known = knownVideoIds instanceof Set ? knownVideoIds : new Set(knownVideoIds || []);
    const anchors = rootNode.querySelectorAll(CARD_SELECTOR);
    const targets = new Map();
    for (const anchor of anchors) {
      const videoId = extractVideoId(anchor.href);
      const target = findThumbnailTarget(anchor);
      if (videoId && target && !targets.has(target)) targets.set(target, videoId);
    }

    let marked = 0;
    for (const [target, videoId] of targets) {
      const isKnown = Boolean(videoId && known.has(videoId));
      target.classList.toggle(MARK_CLASS, isKnown);
      const badges = Array.from(target.querySelectorAll(`:scope > .${BADGE_CLASS}`));
      if (isKnown) {
        marked += 1;
        if (badges.length === 0) {
          const badge = target.ownerDocument.createElement("span");
          badge.className = BADGE_CLASS;
          badge.textContent = "COLLECTED";
          badge.setAttribute("aria-label", "Already collected");
          target.appendChild(badge);
        }
        for (const duplicate of badges.slice(1)) duplicate.remove();
      } else {
        for (const badge of badges) badge.remove();
      }
    }
    return marked;
  }

  return {
    BADGE_CLASS,
    CARD_CONTAINER_SELECTOR,
    CARD_SELECTOR,
    MARK_CLASS,
    VIDEO_ID_PATTERN,
    canonicalUrl,
    clearCollectionInState,
    extractVideoId,
    findThumbnailTarget,
    forgetVideoInState,
    importKnownIntoState,
    markKnownVideoCards,
    mergeKnownVideoIds,
    normalizeState,
    parseKnownVideoIds,
    recordVideoInState
  };
});
