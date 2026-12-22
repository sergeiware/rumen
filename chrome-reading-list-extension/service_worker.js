const ALARM_NAME = "sync-reading-list";
const ALARM_PERIOD_MINUTES = 30;
const EXTENSION_ORIGIN = "chrome-extension://kcmhpnajmplpnlajfagepopcglodhgla/";
const LAST_ACKNOWLEDGED_SNAPSHOT_ID = "lastAcknowledgedSnapshotId";
const LAST_DIAGNOSTIC = "lastDiagnostic";
const NATIVE_HOST_NAME = "com.rumen.chrome_reading_list";
const SNAPSHOT_SCHEMA_VERSION = 1;

function requireReadingListEntry(entry) {
  if (typeof entry !== "object" || entry === null) {
    throw new Error("Reading List contains a non-object entry");
  }
  const normalized = {
    url: entry.url,
    title: entry.title,
    hasBeenRead: entry.hasBeenRead,
    creationTime: entry.creationTime,
    lastUpdateTime: entry.lastUpdateTime,
  };
  if (typeof normalized.url !== "string" || normalized.url.length === 0) {
    throw new Error("Reading List entry URL must be a non-empty string");
  }
  if (typeof normalized.title !== "string" || typeof normalized.hasBeenRead !== "boolean") {
    throw new Error("Reading List entry has an invalid title or read state");
  }
  for (const key of ["creationTime", "lastUpdateTime"]) {
    if (!Number.isInteger(normalized[key]) || normalized[key] < 0) {
      throw new Error(`Reading List entry ${key} must be a non-negative millisecond integer`);
    }
  }
  return normalized;
}

async function snapshotId(items) {
  const canonical = JSON.stringify({ schemaVersion: SNAPSHOT_SCHEMA_VERSION, items });
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonical));
  const hex = [...new Uint8Array(digest)].map((byte) => byte.toString(16).padStart(2, "0")).join("");
  return `reading-list-${hex}`;
}

async function normalizeSnapshot(entries) {
  if (!Array.isArray(entries)) {
    throw new Error("chrome.readingList.query returned a non-array result");
  }
  const items = entries.map(requireReadingListEntry).sort((left, right) => {
    const byUrl = left.url.localeCompare(right.url);
    if (byUrl !== 0) {
      return byUrl;
    }
    return left.lastUpdateTime - right.lastUpdateTime;
  });
  return {
    schemaVersion: SNAPSHOT_SCHEMA_VERSION,
    snapshotId: await snapshotId(items),
    items,
  };
}

async function recordDiagnostic(chromeApi, error) {
  await chromeApi.storage.local.set({
    [LAST_DIAGNOSTIC]: { message: error instanceof Error ? error.message : String(error) },
  });
}

async function deliverSnapshot(chromeApi = globalThis.chrome) {
  try {
    if (!chromeApi?.readingList?.query) {
      throw new Error("chrome.readingList API is unavailable");
    }
    const snapshot = await normalizeSnapshot(await chromeApi.readingList.query({}));
    const response = await chromeApi.runtime.sendNativeMessage(NATIVE_HOST_NAME, {
      origin: EXTENSION_ORIGIN,
      snapshot,
    });
    if (!response?.ok) {
      throw new Error(response?.error || "native host rejected the snapshot");
    }
    if (response.snapshotId !== snapshot.snapshotId) {
      throw new Error("native host acknowledged a different snapshot ID");
    }
    await chromeApi.storage.local.set({ [LAST_ACKNOWLEDGED_SNAPSHOT_ID]: snapshot.snapshotId });
  } catch (error) {
    await recordDiagnostic(chromeApi, error);
  }
}

function registerServiceWorker(chromeApi = globalThis.chrome) {
  chromeApi.alarms.create(ALARM_NAME, { periodInMinutes: ALARM_PERIOD_MINUTES });
  chromeApi.runtime.onStartup.addListener(() => deliverSnapshot(chromeApi));
  chromeApi.runtime.onInstalled.addListener(() => deliverSnapshot(chromeApi));
  chromeApi.alarms.onAlarm.addListener((alarm) => {
    if (alarm.name === ALARM_NAME) {
      return deliverSnapshot(chromeApi);
    }
    return undefined;
  });
}

if (globalThis.chrome?.runtime?.id) {
  registerServiceWorker();
}

export {
  ALARM_NAME,
  NATIVE_HOST_NAME,
  SNAPSHOT_SCHEMA_VERSION,
  deliverSnapshot,
  normalizeSnapshot,
  registerServiceWorker,
};
