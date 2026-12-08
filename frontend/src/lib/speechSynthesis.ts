export interface SpeakOptions {
  muted?: boolean;
  rate?: number;
  pitch?: number;
  onStart?: (voiceName: string | null) => void;
  onEnd?: () => void;
  onError?: (reason: string) => void;
}

// Keep a strong module-level reference so Chrome does not garbage-collect
// the active SpeechSynthesisUtterance before onstart/onend fire.
let activeUtterance: SpeechSynthesisUtterance | null = null;
let cachedVoices: SpeechSynthesisVoice[] = [];

export function isSpeechSynthesisSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    'speechSynthesis' in window &&
    typeof window.SpeechSynthesisUtterance !== 'undefined'
  );
}

export function stopInterviewerSpeech(): void {
  if (activeUtterance) {
    activeUtterance.onstart = null;
    activeUtterance.onend = null;
    activeUtterance.onerror = null;
    activeUtterance = null;
  }
  if (!isSpeechSynthesisSupported()) return;
  try {
    window.speechSynthesis.cancel();
  } catch {
    // Ignore browser speech cancel errors
  }
}

/**
 * Call synchronously inside a user click handler (e.g. Start Interview) so
 * Chrome registers user activation for speechSynthesis before async API calls.
 */
export function unlockSpeechSynthesis(): void {
  if (!isSpeechSynthesisSupported()) return;
  try {
    const prime = new window.SpeechSynthesisUtterance(' ');
    prime.volume = 0;
    prime.rate = 10;
    window.speechSynthesis.speak(prime);
  } catch {
    // Best-effort user gesture unlock
  }
}

export async function waitForVoices(timeoutMs = 1500): Promise<SpeechSynthesisVoice[]> {
  if (!isSpeechSynthesisSupported()) return [];

  const immediate = window.speechSynthesis.getVoices();
  if (immediate && immediate.length > 0) {
    cachedVoices = immediate;
    return immediate;
  }

  return new Promise<SpeechSynthesisVoice[]>((resolve) => {
    let settled = false;
    const finish = (voices: SpeechSynthesisVoice[]) => {
      if (settled) return;
      settled = true;
      window.speechSynthesis.removeEventListener('voiceschanged', onVoicesChanged);
      window.clearTimeout(timer);
      if (voices.length > 0) cachedVoices = voices;
      resolve(voices.length > 0 ? voices : cachedVoices);
    };

    const onVoicesChanged = () => {
      const loaded = window.speechSynthesis.getVoices();
      if (loaded && loaded.length > 0) {
        finish(loaded);
      }
    };

    window.speechSynthesis.addEventListener('voiceschanged', onVoicesChanged);
    const timer = window.setTimeout(() => {
      finish(window.speechSynthesis.getVoices() || []);
    }, timeoutMs);
  });
}

export function pickInterviewerVoice(
  personality: string,
  voices?: SpeechSynthesisVoice[]
): SpeechSynthesisVoice | null {
  if (!isSpeechSynthesisSupported()) return null;
  const list = voices && voices.length > 0 ? voices : window.speechSynthesis.getVoices();
  if (!list || list.length === 0) return null;

  const english = list.filter((v) => v.lang.toLowerCase().startsWith('en'));
  const pool = english.length > 0 ? english : list;

  const preferredKeywords =
    personality === 'friendly'
      ? ['aria', 'jenny', 'samantha', 'google us english', 'natural']
      : personality === 'technical' || personality === 'challenging'
      ? ['guy', 'daniel', 'david', 'google uk english male', 'natural']
      : ['ava', 'emma', 'google us english', 'microsoft', 'natural'];

  for (const kw of preferredKeywords) {
    const match = pool.find((v) => v.name.toLowerCase().includes(kw));
    if (match) return match;
  }

  return pool.find((v) => v.default) || pool[0] || null;
}

export function speakInterviewerText(
  text: string,
  personality: string,
  options: SpeakOptions = {}
): { supported: boolean; cancel: () => void } {
  const { muted = false, rate = 1.0, pitch = 1.0, onStart, onEnd, onError } = options;

  const trimmed = text.trim();
  if (!trimmed) {
    onError?.('No question text available to speak.');
    return { supported: isSpeechSynthesisSupported(), cancel: () => {} };
  }

  if (muted) {
    const timer = window.setTimeout(() => onEnd?.(), 300);
    return {
      supported: isSpeechSynthesisSupported(),
      cancel: () => window.clearTimeout(timer),
    };
  }

  if (!isSpeechSynthesisSupported()) {
    onError?.('Browser speech synthesis is unavailable. Please read the question below.');
    return { supported: false, cancel: () => {} };
  }

  let cancelled = false;
  let started = false;
  let settled = false;
  let startWatchdog = 0;
  let endWatchdog = 0;

  const cleanup = () => {
    if (startWatchdog) window.clearTimeout(startWatchdog);
    if (endWatchdog) window.clearTimeout(endWatchdog);
  };

  const finishEnd = () => {
    if (settled || cancelled) return;
    settled = true;
    cleanup();
    activeUtterance = null;
    onEnd?.();
  };

  const finishError = (msg: string) => {
    if (settled || cancelled) return;
    settled = true;
    cleanup();
    activeUtterance = null;
    onError?.(msg);
  };

  void (async () => {
    const voices = await waitForVoices(1500);
    if (cancelled) return;

    try {
      // Cancel any prior utterance only right before speaking the new one,
      // yielding briefly so Windows SAPI / Chrome doesn't drop the new utterance.
      if (window.speechSynthesis.speaking || window.speechSynthesis.pending) {
        window.speechSynthesis.cancel();
        await new Promise((r) => window.setTimeout(r, 60));
        if (cancelled) return;
      }

      const utterance = new window.SpeechSynthesisUtterance(trimmed);
      const voice = pickInterviewerVoice(personality, voices);
      if (voice) {
        utterance.voice = voice;
        utterance.lang = voice.lang || 'en-US';
      } else {
        utterance.lang = 'en-US';
      }
      utterance.volume = 1;
      utterance.rate = rate;
      utterance.pitch = pitch;

      // Retain strong reference to prevent Chrome GC mid-speech
      activeUtterance = utterance;

      utterance.onstart = () => {
        if (cancelled) return;
        started = true;
        if (startWatchdog) window.clearTimeout(startWatchdog);
        onStart?.(voice ? voice.name : 'Browser Default Voice');
      };

      utterance.onend = () => {
        finishEnd();
      };

      utterance.onerror = (event) => {
        if (cancelled || event.error === 'interrupted' || event.error === 'canceled') {
          settled = true;
          cleanup();
          activeUtterance = null;
          return;
        }
        if (event.error === 'not-allowed') {
          finishError(
            'Browser blocked automatic speech playback. Click "Retry Speech" or "Test Interviewer Voice" to enable audio.'
          );
          return;
        }
        finishError(
          `Voice playback error (${event.error || 'unknown'}). Read the prompt below or click Retry Speech.`
        );
      };

      // If browser never fires onstart within 3s, report actionable error rather than hanging
      startWatchdog = window.setTimeout(() => {
        if (!started && !settled && !cancelled) {
          finishError(
            'Interviewer audio did not start in this browser. Click "Retry Speech" to play audio or continue reading the prompt.'
          );
        }
      }, 3000);

      // Safety end watchdog in case onend is dropped on very long prompts
      const estimatedMs = Math.max(8000, Math.min(35000, trimmed.split(/\s+/).length * 500 + 4000));
      endWatchdog = window.setTimeout(() => {
        if (started && !settled && !cancelled) {
          finishEnd();
        }
      }, estimatedMs);

      window.speechSynthesis.speak(utterance);
    } catch {
      finishError('Voice playback could not be started. Please read the question below.');
    }
  })();

  return {
    supported: true,
    cancel: () => {
      cancelled = true;
      cleanup();
      stopInterviewerSpeech();
    },
  };
}
