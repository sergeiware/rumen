import assert from "node:assert/strict";
import { access, mkdtemp, readFile, rm } from "node:fs/promises";
import { spawnSync } from "node:child_process";
import os from "node:os";
import path from "node:path";
import test from "node:test";

import {
  ALARM_NAME,
  NATIVE_HOST_NAME,
  SNAPSHOT_SCHEMA_VERSION,
  deliverSnapshot,
  normalizeSnapshot,
  registerServiceWorker,
} from "../../chrome-reading-list-extension/service_worker.js";

function readingListEntry(overrides = {}) {
  return {
    url: "https://example.test/article",
    title: "Example article",
    hasBeenRead: false,
    creationTime: 1_788_404_400_123,
    lastUpdateTime: 1_788_404_400_456,
    ...overrides,
  };
}

function chromeApi({ entries = [readingListEntry()], send = async () => ({ ok: true }) } = {}) {
  const storage = {};
  const startupListeners = [];
  const installedListeners = [];
  const alarmListeners = [];
  const diagnostics = [];
  return {
    alarms: {
      create: (name, info) => diagnostics.push({ alarm: { name, info } }),
      onAlarm: { addListener: (listener) => alarmListeners.push(listener) },
    },
    readingList: { query: async () => entries },
    runtime: {
      sendNativeMessage: async (name, message) => {
        diagnostics.push({ native: { name, message } });
        return send(name, message);
      },
      onStartup: { addListener: (listener) => startupListeners.push(listener) },
      onInstalled: { addListener: (listener) => installedListeners.push(listener) },
    },
    storage: {
      local: {
        get: async (key) => ({ [key]: storage[key] }),
        set: async (values) => Object.assign(storage, values),
      },
    },
    _alarmListeners: alarmListeners,
    _diagnostics: diagnostics,
    _installedListeners: installedListeners,
    _startupListeners: startupListeners,
    _storage: storage,
  };
}

function nativeFrame(message) {
  const body = Buffer.from(JSON.stringify(message));
  const size = Buffer.alloc(4);
  size.writeUInt32LE(body.length);
  return Buffer.concat([size, body]);
}

function nativeResponse(stdout) {
  const length = stdout.readUInt32LE(0);
  return JSON.parse(stdout.subarray(4, 4 + length).toString("utf8"));
}

test("test_manifest_when_packaged_then_declares_mv3_reading_list_alarm_native_permissions", async () => {
  const manifest = JSON.parse(
    await readFile(new URL("../../chrome-reading-list-extension/manifest.json", import.meta.url)),
  );

  assert.equal(manifest.manifest_version, 3);
  assert.equal(manifest.minimum_chrome_version, "120");
  assert.deepEqual(
    new Set(manifest.permissions),
    new Set(["alarms", "nativeMessaging", "readingList", "storage"]),
  );
});

test("test_normalize_snapshot_when_reading_list_is_unordered_then_emits_deterministic_snapshot", async () => {
  const first = readingListEntry({ url: "https://example.test/z", title: "Z", lastUpdateTime: 2 });
  const second = readingListEntry({ url: "https://example.test/a", title: "A", lastUpdateTime: 3 });

  const left = await normalizeSnapshot([first, second]);
  const right = await normalizeSnapshot([second, first]);

  assert.equal(left.schemaVersion, SNAPSHOT_SCHEMA_VERSION);
  assert.deepEqual(left, right);
  assert.deepEqual(left.items.map((item) => item.url), ["https://example.test/a", "https://example.test/z"]);
});

test("test_worker_when_started_or_alarm_fires_then_queries_and_sends_snapshot_through_host", async () => {
  const api = chromeApi();
  registerServiceWorker(api);

  assert.equal(api._diagnostics[0].alarm.name, ALARM_NAME);
  assert.equal(api._startupListeners.length, 1);
  assert.equal(api._alarmListeners.length, 1);

  await api._startupListeners[0]();
  await api._alarmListeners[0]({ name: ALARM_NAME });

  const deliveries = api._diagnostics.filter(({ native }) => native);
  assert.equal(deliveries.length, 2);
  assert.equal(deliveries[0].native.name, NATIVE_HOST_NAME);
  assert.equal(deliveries[0].native.message.snapshot.schemaVersion, SNAPSHOT_SCHEMA_VERSION);
});

test("test_worker_when_host_acknowledges_then_records_matching_id_and_rejected_delivery_keeps_it", async () => {
  let calls = 0;
  const api = chromeApi({
    send: async (_name, message) => {
      calls += 1;
      return calls === 1
        ? { ok: true, snapshotId: message.snapshot.snapshotId }
        : { ok: false, error: "inbox unavailable" };
    },
  });

  await deliverSnapshot(api);
  const acknowledged = api._storage.lastAcknowledgedSnapshotId;
  await deliverSnapshot(api);

  assert.equal(typeof acknowledged, "string");
  assert.equal(api._storage.lastAcknowledgedSnapshotId, acknowledged);
  assert.match(api._storage.lastDiagnostic.message, /inbox unavailable/);
});

test("test_worker_when_api_or_native_delivery_fails_then_records_diagnostic_and_preserves_acknowledgement", async () => {
  const unavailable = chromeApi();
  unavailable.readingList = undefined;
  unavailable._storage.lastAcknowledgedSnapshotId = "previous-ack";

  await deliverSnapshot(unavailable);

  assert.equal(unavailable._storage.lastAcknowledgedSnapshotId, "previous-ack");
  assert.match(unavailable._storage.lastDiagnostic.message, /unavailable/);

  const failedConnection = chromeApi({ send: async () => Promise.reject(new Error("host offline")) });
  failedConnection._storage.lastAcknowledgedSnapshotId = "previous-ack";

  await deliverSnapshot(failedConnection);

  assert.equal(failedConnection._storage.lastAcknowledgedSnapshotId, "previous-ack");
  assert.match(failedConnection._storage.lastDiagnostic.message, /host offline/);
});

test("test_unpacked_extension_fixture_when_delivery_succeeds_then_native_host_installs_snapshot", async (t) => {
  const inboxDirectory = await mkdtemp(path.join(os.tmpdir(), "rumen-reading-list-"));
  t.after(() => rm(inboxDirectory, { recursive: true }));
  t.after(async () => {
    await assert.rejects(access(inboxDirectory), { code: "ENOENT" });
  });
  const inbox = path.join(inboxDirectory, "inbox.json");
  const api = chromeApi({
    send: async (_name, message) => {
      const result = spawnSync(
        "python3",
        ["scripts/chrome-reading-list-native-host", "--inbox", inbox],
        {
          cwd: new URL("../..", import.meta.url),
          env: { ...process.env, PYTHONPATH: "src" },
          input: nativeFrame(message),
        },
      );
      assert.equal(result.status, 0, result.stderr.toString());
      const response = nativeResponse(result.stdout);
      assert.equal(response.ok, true);
      return response;
    },
  });

  await deliverSnapshot(api);

  const snapshot = JSON.parse(await readFile(inbox));
  assert.equal(snapshot.items[0].url, "https://example.test/article");
  assert.equal(api._storage.lastAcknowledgedSnapshotId, snapshot.snapshotId);
});
