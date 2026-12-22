const HOST_NAME = "com.graze.bookmarks";
const SYNC_ALARM = "graze-bookmark-sync";
const DEFAULT_FOLDER = "graze";
const PULL_LIMIT = 50;

function sendNative(message) {
  return new Promise((resolve, reject) => {
    chrome.runtime.sendNativeMessage(HOST_NAME, message, (response) => {
      if (chrome.runtime.lastError) {
        reject(new Error(chrome.runtime.lastError.message));
        return;
      }
      resolve(response);
    });
  });
}

async function ensureFolder(folderName) {
  const matches = await chrome.bookmarks.search({ title: folderName });
  const existing = matches.find((node) => !node.url);
  if (existing) {
    return existing.id;
  }
  const created = await chrome.bookmarks.create({ title: folderName });
  return created.id;
}

async function createBookmarkIdempotent(item) {
  const existing = await chrome.bookmarks.search({ url: item.url });
  if (existing.length > 0) {
    return true;
  }
  const parentId = await ensureFolder(item.folder || DEFAULT_FOLDER);
  await chrome.bookmarks.create({
    parentId,
    title: item.title || item.url,
    url: item.url
  });
  return true;
}

async function syncQueuedBookmarks() {
  let response;
  try {
    response = await sendNative({ type: "pull", limit: PULL_LIMIT });
  } catch (err) {
    console.warn("graze native host unavailable:", err.message);
    return;
  }
  if (!response || response.type !== "items" || !Array.isArray(response.items)) {
    return;
  }
  const ackIds = [];
  for (const item of response.items) {
    if (!item || !item.id || !item.url) {
      continue;
    }
    try {
      await createBookmarkIdempotent(item);
      ackIds.push(item.id);
    } catch (err) {
      console.warn("graze bookmark create failed:", item.url, err.message);
    }
  }
  if (ackIds.length > 0) {
    await sendNative({ type: "ack", ids: ackIds });
  }
}

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create(SYNC_ALARM, { periodInMinutes: 15 });
  syncQueuedBookmarks();
});

chrome.runtime.onStartup.addListener(() => {
  chrome.alarms.create(SYNC_ALARM, { periodInMinutes: 15 });
  syncQueuedBookmarks();
});

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === SYNC_ALARM) {
    syncQueuedBookmarks();
  }
});
