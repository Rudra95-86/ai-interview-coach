/**
 * Interview Session Storage & Recovery Utility
 *
 * Implements DEF-03 and DEF-04:
 * 1. Safe IndexedDB persistence for large video and audio blobs (avoiding localStorage limits).
 * 2. Scoped localStorage for interview text progress and question index.
 * 3. Session isolation so cleaning up one session does not delete another active session.
 * 4. Error-safe cleanup: data is preserved if submission fails or is pending.
 */

const DB_NAME = 'AIInterviewCoachDB';
const DB_VERSION = 1;
const MEDIA_STORE = 'session_media';

export interface PersistedMediaRecord {
  id: string; // `${sessionId}_${questionIndex}_${type}`
  sessionId: number;
  questionIndex: number;
  type: 'video' | 'audio';
  blob: Blob;
  mimeType: string;
  createdAt: number;
}

export interface SessionProgress {
  sessionId: number;
  currentQIndex: number;
  transcripts: string[];
  durations: number[];
  updatedAt: number;
}

function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof window === 'undefined' || !window.indexedDB) {
      reject(new Error('IndexedDB is not supported in this browser environment.'));
      return;
    }
    const request = window.indexedDB.open(DB_NAME, DB_VERSION);
    request.onerror = () => reject(request.error);
    request.onsuccess = () => resolve(request.result);
    request.onupgradeneeded = (event) => {
      const db = (event.target as IDBOpenDBRequest).result;
      if (!db.objectStoreNames.contains(MEDIA_STORE)) {
        const store = db.createObjectStore(MEDIA_STORE, { keyPath: 'id' });
        store.createIndex('sessionId', 'sessionId', { unique: false });
      }
    };
  });
}

export async function saveMediaBlob(
  sessionId: number,
  questionIndex: number,
  type: 'video' | 'audio',
  blob: Blob
): Promise<void> {
  try {
    const db = await openDB();
    const id = `${sessionId}_${questionIndex}_${type}`;
    const record: PersistedMediaRecord = {
      id,
      sessionId,
      questionIndex,
      type,
      blob,
      mimeType: blob.type,
      createdAt: Date.now(),
    };
    return new Promise((resolve, reject) => {
      const tx = db.transaction(MEDIA_STORE, 'readwrite');
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
      const store = tx.objectStore(MEDIA_STORE);
      store.put(record);
    });
  } catch (err) {
    console.warn(`[interviewStorage] Failed to save ${type} blob for session ${sessionId}, q ${questionIndex}:`, err);
  }
}

export async function getMediaBlob(
  sessionId: number,
  questionIndex: number,
  type: 'video' | 'audio'
): Promise<Blob | null> {
  try {
    const db = await openDB();
    const id = `${sessionId}_${questionIndex}_${type}`;
    return new Promise((resolve, reject) => {
      const tx = db.transaction(MEDIA_STORE, 'readonly');
      const store = tx.objectStore(MEDIA_STORE);
      const request = store.get(id);
      request.onsuccess = () => {
        const result = request.result as PersistedMediaRecord | undefined;
        resolve(result?.blob || null);
      };
      request.onerror = () => reject(request.error);
    });
  } catch (err) {
    console.warn(`[interviewStorage] Failed to get ${type} blob:`, err);
    return null;
  }
}

export async function getAllMediaForSession(sessionId: number): Promise<{
  videoRecordings: Array<Blob | null>;
  audioRecordings: Array<Blob | null>;
}> {
  const result: {
    videoRecordings: Array<Blob | null>;
    audioRecordings: Array<Blob | null>;
  } = {
    videoRecordings: [],
    audioRecordings: [],
  };

  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(MEDIA_STORE, 'readonly');
      const store = tx.objectStore(MEDIA_STORE);
      const index = store.index('sessionId');
      const request = index.getAll(sessionId);

      request.onsuccess = () => {
        const records = (request.result || []) as PersistedMediaRecord[];
        records.forEach((rec) => {
          if (rec.type === 'video') {
            result.videoRecordings[rec.questionIndex] = rec.blob;
          } else if (rec.type === 'audio') {
            result.audioRecordings[rec.questionIndex] = rec.blob;
          }
        });
        resolve(result);
      };
      request.onerror = () => reject(request.error);
    });
  } catch (err) {
    console.warn(`[interviewStorage] Failed to get all media for session ${sessionId}:`, err);
    return result;
  }
}

export async function clearSessionMedia(sessionId: number): Promise<void> {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(MEDIA_STORE, 'readwrite');
      const store = tx.objectStore(MEDIA_STORE);
      const index = store.index('sessionId');
      const request = index.getAllKeys(sessionId);

      request.onsuccess = () => {
        const keys = request.result || [];
        keys.forEach((key) => store.delete(key));
      };
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
  } catch (err) {
    console.warn(`[interviewStorage] Failed to clear media for session ${sessionId}:`, err);
  }
}

// Scoped localStorage progress helpers
const SESSION_PROGRESS_KEY_PREFIX = 'interview_session_progress_';

export function saveSessionProgress(sessionId: number, progress: SessionProgress): void {
  try {
    localStorage.setItem(
      `${SESSION_PROGRESS_KEY_PREFIX}${sessionId}`,
      JSON.stringify(progress)
    );
  } catch (err) {
    console.warn(`[interviewStorage] Failed to save progress for session ${sessionId}:`, err);
  }
}

export function getSessionProgress(sessionId: number): SessionProgress | null {
  try {
    const raw = localStorage.getItem(`${SESSION_PROGRESS_KEY_PREFIX}${sessionId}`);
    if (!raw) return null;
    return JSON.parse(raw) as SessionProgress;
  } catch (err) {
    console.warn(`[interviewStorage] Failed to parse progress for session ${sessionId}:`, err);
    return null;
  }
}

export function clearSessionProgress(sessionId: number): void {
  try {
    localStorage.removeItem(`${SESSION_PROGRESS_KEY_PREFIX}${sessionId}`);
  } catch (err) {
    console.warn(`[interviewStorage] Failed to clear progress for session ${sessionId}:`, err);
  }
}

/**
 * Cleans up stored data ONLY for the specified sessionId.
 * DEF-04: Guarantees that another active session's data is never deleted,
 * and leaves progress intact if called only upon verified successful submission.
 */
export async function clearSessionData(sessionId: number): Promise<void> {
  // 1. Remove session-scoped progress
  clearSessionProgress(sessionId);

  // 2. Clear IndexedDB blobs for this session
  await clearSessionMedia(sessionId);

  // 3. Remove global keys only if they belong to this specific session
  try {
    const activeSessionId = localStorage.getItem('interview_session_id');
    if (activeSessionId === String(sessionId)) {
      localStorage.removeItem('interview_session_id');
      localStorage.removeItem('interview_questions');
      localStorage.removeItem('interview_question_warning');
    }
  } catch (err) {
    console.warn('[interviewStorage] Failed to clean localStorage globals:', err);
  }
}

