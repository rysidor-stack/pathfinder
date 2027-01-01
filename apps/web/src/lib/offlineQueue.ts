/**
 * IndexedDB-backed offline packet queue for zero-connectivity backcountry handoff.
 * Persists queued PF1 micro-packets across page reloads and airplane mode, with
 * automatic in-memory fallback when IndexedDB is unavailable or restricted.
 */

export interface QueuedOfflineRecord {
  eventId: string;
  missionId: string;
  packet: string;
  gsm7Septets: number;
  createdAtUnixMs: number;
  kind: "track" | "clue" | "acoustic";
  summary: string;
  synced: boolean;
}

const DB_NAME = "pathfinder_offline_v1";
const DB_VERSION = 1;
const STORE_NAME = "pending_packets";
const MISSION_INDEX = "by_mission";

const memoryStore = new Map<string, QueuedOfflineRecord>();
let dbPromise: Promise<IDBDatabase | null> | null = null;

function cloneRecord(rec: QueuedOfflineRecord): QueuedOfflineRecord {
  return {
    eventId: rec.eventId,
    missionId: rec.missionId,
    packet: rec.packet,
    gsm7Septets: rec.gsm7Septets,
    createdAtUnixMs: rec.createdAtUnixMs,
    kind: rec.kind,
    summary: rec.summary,
    synced: Boolean(rec.synced),
  };
}

function sortRecords(records: QueuedOfflineRecord[]): QueuedOfflineRecord[] {
  return records.sort((a, b) => {
    if (a.createdAtUnixMs !== b.createdAtUnixMs) {
      return a.createdAtUnixMs - b.createdAtUnixMs;
    }
    return a.eventId.localeCompare(b.eventId);
  });
}

function hasIndexedDb(): boolean {
  try {
    return (
      typeof indexedDB !== "undefined" &&
      indexedDB !== null &&
      typeof indexedDB.open === "function"
    );
  } catch {
    return false;
  }
}

function openOfflineDb(): Promise<IDBDatabase | null> {
  if (!hasIndexedDb()) {
    return Promise.resolve(null);
  }
  if (dbPromise) {
    return dbPromise;
  }

  dbPromise = new Promise<IDBDatabase | null>((resolve) => {
    let request: IDBOpenDBRequest;
    try {
      request = indexedDB.open(DB_NAME, DB_VERSION);
    } catch {
      dbPromise = null;
      resolve(null);
      return;
    }

    request.onupgradeneeded = () => {
      const db = request.result;
      const store = db.objectStoreNames.contains(STORE_NAME)
        ? request.transaction?.objectStore(STORE_NAME)
        : db.createObjectStore(STORE_NAME, { keyPath: "eventId" });
      if (store && !store.indexNames.contains(MISSION_INDEX)) {
        store.createIndex(MISSION_INDEX, "missionId", { unique: false });
      }
    };

    request.onsuccess = () => {
      const db = request.result;
      db.onclose = () => {
        dbPromise = null;
      };
      db.onversionchange = () => {
        db.close();
        dbPromise = null;
      };
      resolve(db);
    };

    request.onerror = () => {
      dbPromise = null;
      resolve(null);
    };

    request.onblocked = () => {
      dbPromise = null;
      resolve(null);
    };
  });

  return dbPromise;
}

function requestToPromise<T>(request: IDBRequest<T>): Promise<T> {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error("IndexedDB request failed."));
  });
}

function waitForTransaction(tx: IDBTransaction): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed."));
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted."));
  });
}

function saveToMemory(rec: QueuedOfflineRecord): void {
  const existing = memoryStore.get(rec.eventId);
  memoryStore.set(rec.eventId, {
    ...cloneRecord(rec),
    synced: Boolean(existing?.synced || rec.synced),
  });
}

/**
 * Persists an offline packet record idempotently by `eventId`.
 * Re-saving an already-synced `eventId` preserves its `synced: true` state.
 */
export async function saveOfflineRecord(rec: QueuedOfflineRecord): Promise<void> {
  const normalized = cloneRecord(rec);
  const db = await openOfflineDb();
  if (!db) {
    saveToMemory(normalized);
    return;
  }

  try {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const existing = (await requestToPromise(store.get(normalized.eventId))) as
      | QueuedOfflineRecord
      | undefined;
    const merged: QueuedOfflineRecord = {
      ...normalized,
      synced: Boolean(existing?.synced || normalized.synced),
    };
    store.put(merged);
    await waitForTransaction(tx);
  } catch {
    saveToMemory(normalized);
  }
}

/**
 * Lists all queued offline records for a mission in deterministic chronological order.
 */
export async function listOfflineRecords(missionId: string): Promise<QueuedOfflineRecord[]> {
  const db = await openOfflineDb();
  if (!db) {
    const matching: QueuedOfflineRecord[] = [];
    for (const rec of memoryStore.values()) {
      if (rec.missionId === missionId) {
        matching.push(cloneRecord(rec));
      }
    }
    return sortRecords(matching);
  }

  try {
    const tx = db.transaction(STORE_NAME, "readonly");
    const store = tx.objectStore(STORE_NAME);
    let raw: QueuedOfflineRecord[];
    if (store.indexNames.contains(MISSION_INDEX) && typeof IDBKeyRange !== "undefined") {
      const idx = store.index(MISSION_INDEX);
      raw = (await requestToPromise(idx.getAll(IDBKeyRange.only(missionId)))) as QueuedOfflineRecord[];
    } else {
      const all = (await requestToPromise(store.getAll())) as QueuedOfflineRecord[];
      raw = all.filter((r) => r.missionId === missionId);
    }
    await waitForTransaction(tx);
    return sortRecords(raw.map(cloneRecord));
  } catch {
    const matching: QueuedOfflineRecord[] = [];
    for (const rec of memoryStore.values()) {
      if (rec.missionId === missionId) {
        matching.push(cloneRecord(rec));
      }
    }
    return sortRecords(matching);
  }
}

/**
 * Marks a queued offline record as synced once HQ confirms idempotent merge.
 */
export async function markRecordSynced(eventId: string): Promise<void> {
  const db = await openOfflineDb();
  if (!db) {
    const existing = memoryStore.get(eventId);
    if (existing) {
      memoryStore.set(eventId, { ...existing, synced: true });
    }
    return;
  }

  try {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    const existing = (await requestToPromise(store.get(eventId))) as
      | QueuedOfflineRecord
      | undefined;
    if (existing && !existing.synced) {
      store.put({ ...existing, synced: true });
    }
    await waitForTransaction(tx);
  } catch {
    const existing = memoryStore.get(eventId);
    if (existing) {
      memoryStore.set(eventId, { ...existing, synced: true });
    }
  }
}

/**
 * Deletes only records belonging to `missionId` whose `synced` flag is true.
 */
export async function clearSyncedRecords(missionId: string): Promise<void> {
  const db = await openOfflineDb();
  if (!db) {
    for (const [id, rec] of memoryStore.entries()) {
      if (rec.missionId === missionId && rec.synced) {
        memoryStore.delete(id);
      }
    }
    return;
  }

  try {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const store = tx.objectStore(STORE_NAME);
    let records: QueuedOfflineRecord[];
    if (store.indexNames.contains(MISSION_INDEX) && typeof IDBKeyRange !== "undefined") {
      const idx = store.index(MISSION_INDEX);
      records = (await requestToPromise(
        idx.getAll(IDBKeyRange.only(missionId))
      )) as QueuedOfflineRecord[];
    } else {
      const all = (await requestToPromise(store.getAll())) as QueuedOfflineRecord[];
      records = all.filter((r) => r.missionId === missionId);
    }
    for (const rec of records) {
      if (rec.missionId === missionId && rec.synced) {
        store.delete(rec.eventId);
      }
    }
    await waitForTransaction(tx);
  } catch {
    for (const [id, rec] of memoryStore.entries()) {
      if (rec.missionId === missionId && rec.synced) {
        memoryStore.delete(id);
      }
    }
  }
}
