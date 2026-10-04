let lastUrl = location.href;
let feedbackTimer;

function getCurrentVideo() {
  const url = new URL(location.href);
  if (url.pathname !== "/watch") return null;
  const videoId = url.searchParams.get("v");
  if (!videoId) return null;

  const heading = document.querySelector("h1.ytd-watch-metadata yt-formatted-string");
  const metaTitle = document.querySelector('meta[name="title"]')?.content;
  const pageTitle = document.title.replace(/\s*-\s*YouTube\s*$/, "").trim();
  const title = heading?.textContent?.trim() || metaTitle?.trim() || pageTitle || undefined;
  return { videoId, title };
}

async function captureCurrentVideo() {
  const video = getCurrentVideo();
  if (!video) return;
  try {
    const response = await chrome.runtime.sendMessage({ type: "record-video", video });
    if (response?.added) showFeedback();
  } catch {
    // The extension may have been reloaded while this tab was open.
  }
}

function captureWithTitleRetries() {
  captureCurrentVideo();
  window.setTimeout(captureCurrentVideo, 700);
  window.setTimeout(captureCurrentVideo, 2000);
}

function handlePossibleNavigation() {
  if (location.href === lastUrl) return;
  lastUrl = location.href;
  captureWithTitleRetries();
}

function showFeedback() {
  let notice = document.getElementById("challenge-collector-notice");
  if (!notice) {
    notice = document.createElement("div");
    notice.id = "challenge-collector-notice";
    Object.assign(notice.style, {
      position: "fixed", right: "18px", bottom: "18px", zIndex: "2147483647",
      padding: "10px 14px", borderRadius: "8px", background: "rgba(20,20,20,.92)",
      color: "white", font: "13px/1.4 Arial,sans-serif", boxShadow: "0 2px 12px rgba(0,0,0,.35)",
      pointerEvents: "none", transition: "opacity 160ms ease"
    });
    document.documentElement.appendChild(notice);
  }
  notice.textContent = "Challenge video saved";
  notice.style.opacity = "1";
  clearTimeout(feedbackTimer);
  feedbackTimer = setTimeout(() => { notice.style.opacity = "0"; }, 1600);
}

document.addEventListener("yt-navigate-finish", () => {
  lastUrl = location.href;
  captureWithTitleRetries();
});
window.addEventListener("popstate", handlePossibleNavigation);
new MutationObserver(handlePossibleNavigation).observe(document.documentElement, { childList: true, subtree: true });

chrome.storage.onChanged.addListener((changes, area) => {
  if (area === "local" && changes.collectionMode?.newValue === true) captureWithTitleRetries();
});

captureWithTitleRetries();

