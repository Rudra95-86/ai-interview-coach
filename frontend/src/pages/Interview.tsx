import { useState, useEffect, useRef } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { Square, Play, AlertCircle, Loader2, ChevronLeft, ChevronRight } from 'lucide-react';
import { LoaderOne } from '../components/ui/loader-one';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';
import api from '../lib/api';
import {
  INTERVIEW_RECORDING_UPLOADS_COMPLETE,
  type InterviewRecordingUploadsComplete,
} from '../lib/interviewEvents';
import {
  saveMediaBlob,
  getMediaBlob,
  getAllMediaForSession,
  saveSessionProgress,
  getSessionProgress,
  clearSessionData,
} from '../lib/interviewStorage';
import {
  AIInterviewerSession,
  type FollowUpTurnRecord,
} from '../components/interview/AIInterviewerSession';

type SpeechRecognitionResult = {
  isFinal: boolean;
  0: { transcript: string };
};

type SpeechRecognitionEvent = {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResult>;
};

type SpeechRecognitionLike = {
  continuous: boolean;
  interimResults: boolean;
  lang?: string;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};

type SpeechRecognitionWindow = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

type AudioInputDevice = {
  deviceId: string;
  label: string;
};

function monotonicNow(): number {
  return performance.now();
}

function isQuestionList(value: unknown): value is string[] {
  return Array.isArray(value) &&
    value.length > 0 &&
    value.length <= 10 &&
    value.every((question) => typeof question === 'string' && question.trim().length > 0);
}

function readQuestions(routeQuestions: unknown, retryMode: boolean): string[] {
  if (
    isQuestionList(routeQuestions) &&
    (routeQuestions.length === 10 || (retryMode && routeQuestions.length === 1))
  ) return routeQuestions;

  try {
    const storedQuestions: unknown = JSON.parse(localStorage.getItem('interview_questions') || 'null');
    if (isQuestionList(storedQuestions) && storedQuestions.length === 10) return storedQuestions;
  } catch (err) {
    console.error('Unable to read saved interview questions.', err);
  }

  return [];
}

function supportsBrowserSpeechRecognition(): boolean {
  if (typeof window === 'undefined') return false;
  const speechWindow = window as SpeechRecognitionWindow;
  return Boolean(speechWindow.SpeechRecognition || speechWindow.webkitSpeechRecognition);
}

export default function Interview() {
  const navigate = useNavigate();
  const location = useLocation();
  const retryContext = location.state?.retry as { interviewId: number; answerId: number } | undefined;
  const [questions] = useState(() => readQuestions(location.state?.questions, Boolean(retryContext)));
  const generationWarning = location.state?.warning || localStorage.getItem('interview_question_warning');
  const QUESTIONS = questions;

  const [isRecording, setIsRecording] = useState(false);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [audioInputs, setAudioInputs] = useState<AudioInputDevice[]>([]);
  const [selectedAudioInputId, setSelectedAudioInputId] = useState(
    () => localStorage.getItem('preferredMicId') || ''
  );
  const [microphoneLevel, setMicrophoneLevel] = useState(0);
  const [microphoneSignalDetected, setMicrophoneSignalDetected] = useState(false);
  const [error, setError] = useState('');
  const [speechWarning, setSpeechWarning] = useState(() =>
    supportsBrowserSpeechRecognition()
      ? ''
      : 'Live captions are unavailable in this browser. Your recorded answer audio will still be sent for server transcription.',
  );
  const [analyzeVisual, setAnalyzeVisual] = useState(true);
  const videoRef = useRef<HTMLVideoElement>(null);

  const [currentQIndex, setCurrentQIndex] = useState(0);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [recordingElapsedSec, setRecordingElapsedSec] = useState(0);

  useEffect(() => {
    if (!isRecording) {
      return;
    }
    const startedAt = Date.now();
    const timer = window.setInterval(() => {
      setRecordingElapsedSec(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
    return () => {
      window.clearInterval(timer);
      setRecordingElapsedSec(0);
    };
  }, [isRecording]);

  const [transcripts, setTranscripts] = useState<string[]>(Array(QUESTIONS.length).fill(""));
  const [displayTranscript, setDisplayTranscript] = useState("");

  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const microphoneAnimationFrameRef = useRef(0);
  const currentTranscriptRef = useRef("");
  const speechRecognitionStartedRef = useRef(false);
  const acceptingSpeechResultsRef = useRef(false);
  const speechStopResolverRef = useRef<(() => void) | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const recordingsRef = useRef<Array<Blob | null>>(Array(questions.length).fill(null));
  const audioRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioRecordingsRef = useRef<Array<Blob | null>>(Array(questions.length).fill(null));
  const recordingDurationsRef = useRef<number[]>(Array(questions.length).fill(0));
  const recordingStartedAtRef = useRef(0);
  const difficulty = location.state?.difficulty || localStorage.getItem('difficulty') || 'medium';
  const interviewType = location.state?.interviewType || localStorage.getItem('interviewType') || '';
  const targetRole = location.state?.targetRole || localStorage.getItem('targetRole') || '';
  const experienceLevel = location.state?.experienceLevel || localStorage.getItem('experienceLevel') || 'Mid-level';
  const interviewerMode = retryContext
    ? 'self_paced'
    : (location.state?.interviewerMode || localStorage.getItem('interviewerMode') || 'self_paced');
  const interviewerPersonality =
    location.state?.interviewerPersonality || localStorage.getItem('interviewerPersonality') || 'professional';
  const [cameraEnabled, setCameraEnabled] = useState(true);
  const sessionId = location.state?.sessionId || (localStorage.getItem('interview_session_id') ? Number(localStorage.getItem('interview_session_id')) : undefined);
  const [resumedNotice, setResumedNotice] = useState<string>('');

  useEffect(() => {
    if (!sessionId || retryContext) return;
    let isMounted = true;

    const restoreSession = async () => {
      try {
        const localProg = getSessionProgress(sessionId);
        let restoredIndex = localProg?.currentQIndex ?? 0;
        let restoredTranscripts = localProg?.transcripts ? [...localProg.transcripts] : Array(QUESTIONS.length).fill("");
        let restoredDurations = localProg?.durations ? [...localProg.durations] : Array(QUESTIONS.length).fill(0);

        try {
          const res = await api.get(`/interviews/session/${sessionId}`);
          if (res.data?.completed_answers && Array.isArray(res.data.completed_answers)) {
            const serverAnswers = res.data.completed_answers;
            serverAnswers.forEach((ans: { transcript?: string; duration_seconds?: number }, idx: number) => {
              if (idx < QUESTIONS.length) {
                if (ans.transcript && !restoredTranscripts[idx]) {
                  restoredTranscripts[idx] = ans.transcript;
                }
                if (ans.duration_seconds && !restoredDurations[idx]) {
                  restoredDurations[idx] = ans.duration_seconds;
                }
              }
            });
            if (typeof res.data.current_question_index === 'number') {
              restoredIndex = Math.max(restoredIndex, res.data.current_question_index);
            }
          }
        } catch (serverErr) {
          console.warn('[Interview] Server session check unavailable, relying on local recovery:', serverErr);
        }

        const media = await getAllMediaForSession(sessionId);
        if (isMounted) {
          if (media.videoRecordings.length > 0) {
            media.videoRecordings.forEach((blob, idx) => {
              if (blob && idx < QUESTIONS.length) {
                recordingsRef.current[idx] = blob;
              }
            });
          }
          if (media.audioRecordings.length > 0) {
            media.audioRecordings.forEach((blob, idx) => {
              if (blob && idx < QUESTIONS.length) {
                audioRecordingsRef.current[idx] = blob;
              }
            });
          }

          if (restoredTranscripts.some((t) => t.trim().length > 0) || restoredIndex > 0) {
            setTranscripts(restoredTranscripts);
            recordingDurationsRef.current = restoredDurations;
            const validIndex = Math.min(restoredIndex, QUESTIONS.length - 1);
            setCurrentQIndex(validIndex);
            setResumedNotice(`Session restored at Question ${validIndex + 1} of ${QUESTIONS.length}. Previously completed answers are preserved.`);
          }
        }
      } catch (err) {
        console.error('[Interview] Error restoring interview session:', err);
      }
    };

    void restoreSession();
    return () => {
      isMounted = false;
    };
  }, [sessionId, retryContext, QUESTIONS.length]);

  useEffect(() => {
    let cancelled = false;
    let mediaStream: MediaStream | null = null;
    let audioContext: AudioContext | null = null;
    const initMedia = async () => {
      try {
        setMicrophoneSignalDetected(false);
        setMicrophoneLevel(0);
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: {
            ...(selectedAudioInputId ? { deviceId: { exact: selectedAudioInputId } } : {}),
            echoCancellation: false,
            noiseSuppression: false,
            autoGainControl: true,
          },
        });
        if (cancelled) {
          mediaStream.getTracks().forEach((track) => track.stop());
          return;
        }
        setStream(mediaStream);
        if (videoRef.current) {
          videoRef.current.srcObject = mediaStream;
        }
        const devices = await navigator.mediaDevices.enumerateDevices();
        const availableInputs = devices
          .filter((device) => device.kind === 'audioinput')
          .map((device, index) => ({
            deviceId: device.deviceId,
            label: device.label || `Microphone ${index + 1}`,
          }));
        setAudioInputs(availableInputs);
        const activeDeviceId = mediaStream.getAudioTracks()[0]?.getSettings().deviceId;
        if (!selectedAudioInputId && activeDeviceId) {
          setSelectedAudioInputId(activeDeviceId);
        }

        audioContext = new AudioContext();
        const analyser = audioContext.createAnalyser();
        analyser.fftSize = 512;
        audioContext.createMediaStreamSource(mediaStream).connect(analyser);
        audioContextRef.current = audioContext;
        const samples = new Uint8Array(analyser.fftSize);
        let lastLevelUpdate = 0;
        const updateMicrophoneLevel = (timestamp: number) => {
          if (cancelled) return;
          if (timestamp - lastLevelUpdate >= 120) {
            analyser.getByteTimeDomainData(samples);
            const rms = Math.sqrt(
              samples.reduce((total, sample) => total + ((sample - 128) / 128) ** 2, 0) /
                samples.length,
            );
            setMicrophoneLevel(Math.min(100, Math.round(rms * 250)));
            if (rms >= 0.008) {
              setMicrophoneSignalDetected(true);
            }
            lastLevelUpdate = timestamp;
          }
          microphoneAnimationFrameRef.current = window.requestAnimationFrame(updateMicrophoneLevel);
        };
        microphoneAnimationFrameRef.current = window.requestAnimationFrame(updateMicrophoneLevel);
      } catch {
        if (!cancelled) {
          setError('Camera and microphone access failed. Check browser permissions and the selected input device.');
        }
      }
    };
    initMedia();

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(microphoneAnimationFrameRef.current);
      audioContextRef.current = null;
      if (audioContext) void audioContext.close();
      if (mediaStream) mediaStream.getTracks().forEach(track => track.stop());
    };
  }, [selectedAudioInputId]);

  useEffect(() => {
    const SpeechRecognition = (window as SpeechRecognitionWindow).SpeechRecognition ||
      (window as SpeechRecognitionWindow).webkitSpeechRecognition;
    if (SpeechRecognition) {
      recognitionRef.current = new SpeechRecognition();
      recognitionRef.current.continuous = true;
      recognitionRef.current.interimResults = true;
      recognitionRef.current.lang = localStorage.getItem('speechLanguage') || 'en-US';
      recognitionRef.current.onerror = () => {
        setSpeechWarning('Browser captions failed. Your recorded answer audio will still be sent for server transcription.');
      };

      recognitionRef.current.onresult = (event) => {
        if (!acceptingSpeechResultsRef.current) return;
        currentTranscriptRef.current = Array.from(event.results)
          .map((result) => result[0].transcript.trim())
          .filter(Boolean)
          .join(' ');
        setDisplayTranscript(currentTranscriptRef.current);
      };
      recognitionRef.current.onend = () => {
        speechRecognitionStartedRef.current = false;
        acceptingSpeechResultsRef.current = false;
        speechStopResolverRef.current?.();
      };
    }

    return () => {
      if (SpeechRecognition && recognitionRef.current) recognitionRef.current.stop();
    };
  }, []);

  const stopSpeechRecognition = () => new Promise<void>((resolve) => {
    const recognition = recognitionRef.current;
    if (!recognition || !speechRecognitionStartedRef.current) {
      resolve();
      return;
    }

    let timeoutId = 0;
    const finish = () => {
      window.clearTimeout(timeoutId);
      speechRecognitionStartedRef.current = false;
      acceptingSpeechResultsRef.current = false;
      speechStopResolverRef.current = null;
      resolve();
    };
    speechStopResolverRef.current = finish;
    timeoutId = window.setTimeout(finish, 3000);
    try {
      recognition.stop();
    } catch (stopError) {
      console.error('Unable to stop browser speech recognition cleanly.', stopError);
      finish();
    }
  });

  const testMicrophone = async () => {
    if (!audioContextRef.current) {
      setSpeechWarning('Microphone testing is unavailable. Check browser permissions and the selected input device.');
      return;
    }
    try {
      await audioContextRef.current.resume();
      setSpeechWarning('Speak a few words and confirm the microphone level meter moves before recording.');
    } catch (resumeError) {
      console.error('Unable to start microphone input monitoring.', resumeError);
      setSpeechWarning('Microphone testing could not start. Check browser permissions and the selected input device.');
    }
  };

  const handleToggleRecording = async () => {
    if (isRecording) {
      setIsRecording(false);
      const speechRecognitionStopped = stopSpeechRecognition();

      const recorder = mediaRecorderRef.current;
      const audioRecorder = audioRecorderRef.current;
      await Promise.all([
        speechRecognitionStopped,
        recorder && recorder.state !== 'inactive'
          ? new Promise<void>((resolve) => {
              recorder.addEventListener('stop', () => {
                if (recordingChunksRef.current.length > 0) {
                  recordingsRef.current[currentQIndex] = new Blob(recordingChunksRef.current, {
                    type: recorder.mimeType || 'video/webm',
                  });
                }
                recordingDurationsRef.current[currentQIndex] = Math.max(
                  1,
                  Math.round((monotonicNow() - recordingStartedAtRef.current) / 1000),
                );
                resolve();
              }, { once: true });
              recorder.stop();
            })
          : Promise.resolve(),
        audioRecorder && audioRecorder.state !== 'inactive'
          ? new Promise<void>((resolve) => {
              audioRecorder.addEventListener('stop', () => {
                if (audioChunksRef.current.length > 0) {
                  audioRecordingsRef.current[currentQIndex] = new Blob(audioChunksRef.current, {
                    type: audioRecorder.mimeType || 'audio/webm',
                  });
                }
                resolve();
              }, { once: true });
              audioRecorder.stop();
            })
          : Promise.resolve(),
      ]);

      const finalSpoken = currentTranscriptRef.current.trim();
      if (!finalSpoken) {
        setSpeechWarning(
          'No live transcript was captured for this answer. Its saved microphone audio will be transcribed after upload.',
        );
      }

      const nextTranscripts = [...transcripts];
      nextTranscripts[currentQIndex] = finalSpoken;
      setTranscripts(nextTranscripts);

      const currentDuration = recordingDurationsRef.current[currentQIndex] || 0;
      const nextQIndex = currentQIndex < QUESTIONS.length - 1 ? currentQIndex + 1 : currentQIndex;

      if (sessionId && !retryContext) {
        const videoBlob = recordingsRef.current[currentQIndex];
        if (videoBlob) {
          void saveMediaBlob(sessionId, currentQIndex, 'video', videoBlob);
        }
        const audioBlob = audioRecordingsRef.current[currentQIndex];
        if (audioBlob) {
          void saveMediaBlob(sessionId, currentQIndex, 'audio', audioBlob);
        }

        saveSessionProgress(sessionId, {
          sessionId,
          currentQIndex: nextQIndex,
          transcripts: nextTranscripts,
          durations: [...recordingDurationsRef.current],
          updatedAt: Date.now(),
        });

        api.put(`/interviews/session/${sessionId}/answer`, {
          question_index: currentQIndex,
          transcript: finalSpoken,
          duration_seconds: currentDuration,
        }).catch((err) => {
          console.warn('[Interview] Server incremental progress sync failed (stored locally in IndexedDB):', err);
        });
      }

      currentTranscriptRef.current = "";
      setDisplayTranscript("");

      if (currentQIndex < QUESTIONS.length - 1) {
        setCurrentQIndex(nextQIndex);
      } else {
        handleSubmitInterview(nextTranscripts);
      }
    } else {
      if (!stream) {
        setError('Wait for camera and microphone setup to finish before recording.');
        return;
      }
      if (audioContextRef.current?.state === 'suspended') {
        await audioContextRef.current.resume();
      }
      if (typeof MediaRecorder === 'undefined') {
        setError('This browser cannot record interview video. Try a current version of Chrome or Edge.');
        return;
      }

      const supportedMimeType = ['video/webm;codecs=vp8,opus', 'video/webm;codecs=vp9,opus', 'video/webm']
        .find((mimeType) => MediaRecorder.isTypeSupported(mimeType));
      const recorder = supportedMimeType
        ? new MediaRecorder(stream, { mimeType: supportedMimeType })
        : new MediaRecorder(stream);
      recordingChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) recordingChunksRef.current.push(event.data);
      };
      mediaRecorderRef.current = recorder;
      const audioTracks = stream.getAudioTracks();
      if (audioTracks.length > 0) {
        const audioStream = new MediaStream(audioTracks);
        const audioMimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']
          .find((mimeType) => MediaRecorder.isTypeSupported(mimeType));
        const audioRecorder = audioMimeType
          ? new MediaRecorder(audioStream, { mimeType: audioMimeType })
          : new MediaRecorder(audioStream);
        audioChunksRef.current = [];
        audioRecorder.ondataavailable = (event) => {
          if (event.data.size > 0) audioChunksRef.current.push(event.data);
        };
        audioRecorderRef.current = audioRecorder;
        audioRecorder.start(1000);
      }
      recordingStartedAtRef.current = monotonicNow();
      recorder.start(1000);
      setIsRecording(true);
      currentTranscriptRef.current = "";
      setDisplayTranscript("");
      if (recognitionRef.current) {
        try {
          acceptingSpeechResultsRef.current = true;
          recognitionRef.current.start();
          speechRecognitionStartedRef.current = true;
        } catch (e) {
          acceptingSpeechResultsRef.current = false;
          setSpeechWarning('Browser speech recognition could not start. Your recorded answer audio will still be sent for server transcription.');
          console.error("Speech recognition already started", e);
        }
      }
    }
  };

  const handleEndEarly = () => {
    if (mediaRecorderRef.current?.state !== 'inactive') mediaRecorderRef.current?.stop();
    if (audioRecorderRef.current?.state !== 'inactive') audioRecorderRef.current?.stop();
    if (stream) stream.getTracks().forEach(track => track.stop());
    if (recognitionRef.current) recognitionRef.current.stop();
    navigate('/history');
  };

  const handleToggleCamera = () => {
    const next = !cameraEnabled;
    setCameraEnabled(next);
    if (stream) {
      stream.getVideoTracks().forEach((track) => {
        track.enabled = next;
      });
    }
  };

  const startMediaCapture = async () => {
    if (!stream) {
      setError('Wait for camera and microphone setup to finish before recording.');
      return;
    }
    if (audioContextRef.current?.state === 'suspended') {
      await audioContextRef.current.resume();
    }
    if (typeof MediaRecorder === 'undefined') {
      setError('This browser cannot record interview video. Try a current version of Chrome or Edge.');
      return;
    }

    const supportedMimeType = ['video/webm;codecs=vp8,opus', 'video/webm;codecs=vp9,opus', 'video/webm']
      .find((mimeType) => MediaRecorder.isTypeSupported(mimeType));
    const recorder = supportedMimeType
      ? new MediaRecorder(stream, { mimeType: supportedMimeType })
      : new MediaRecorder(stream);
    recordingChunksRef.current = [];
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) recordingChunksRef.current.push(event.data);
    };
    mediaRecorderRef.current = recorder;
    const audioTracks = stream.getAudioTracks();
    if (audioTracks.length > 0) {
      const audioStream = new MediaStream(audioTracks);
      const audioMimeType = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg']
        .find((mimeType) => MediaRecorder.isTypeSupported(mimeType));
      const audioRecorder = audioMimeType
        ? new MediaRecorder(audioStream, { mimeType: audioMimeType })
        : new MediaRecorder(audioStream);
      audioChunksRef.current = [];
      audioRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) audioChunksRef.current.push(event.data);
      };
      audioRecorderRef.current = audioRecorder;
      audioRecorder.start(1000);
    }
    recordingStartedAtRef.current = monotonicNow();
    recorder.start(1000);
    setIsRecording(true);
    currentTranscriptRef.current = "";
    setDisplayTranscript("");
    if (recognitionRef.current) {
      try {
        acceptingSpeechResultsRef.current = true;
        recognitionRef.current.start();
        speechRecognitionStartedRef.current = true;
      } catch (e) {
        acceptingSpeechResultsRef.current = false;
        setSpeechWarning('Browser speech recognition could not start. Your recorded answer audio will still be sent for server transcription.');
        console.error("Speech recognition already started", e);
      }
    }
  };

  const stopMediaCapture = async (): Promise<string> => {
    setIsRecording(false);
    const speechRecognitionStopped = stopSpeechRecognition();

    const recorder = mediaRecorderRef.current;
    const audioRecorder = audioRecorderRef.current;
    await Promise.all([
      speechRecognitionStopped,
      recorder && recorder.state !== 'inactive'
        ? new Promise<void>((resolve) => {
            recorder.addEventListener('stop', () => {
              if (recordingChunksRef.current.length > 0) {
                recordingsRef.current[currentQIndex] = new Blob(recordingChunksRef.current, {
                  type: recorder.mimeType || 'video/webm',
                });
              }
              recordingDurationsRef.current[currentQIndex] = Math.max(
                1,
                Math.round((monotonicNow() - recordingStartedAtRef.current) / 1000),
              );
              resolve();
            }, { once: true });
            recorder.stop();
          })
        : Promise.resolve(),
      audioRecorder && audioRecorder.state !== 'inactive'
        ? new Promise<void>((resolve) => {
            audioRecorder.addEventListener('stop', () => {
              if (audioChunksRef.current.length > 0) {
                audioRecordingsRef.current[currentQIndex] = new Blob(audioChunksRef.current, {
                  type: audioRecorder.mimeType || 'audio/webm',
                });
              }
              resolve();
            }, { once: true });
            audioRecorder.stop();
          })
        : Promise.resolve(),
    ]);

    const finalSpoken = currentTranscriptRef.current.trim();
    currentTranscriptRef.current = "";
    setDisplayTranscript("");
    return finalSpoken;
  };

  const handleSubmitInterview = async (
    finalTranscripts: string[],
    followUpsByQuestion?: Record<number, FollowUpTurnRecord[]>
  ) => {
    setIsSubmitting(true);
    try {
      const answers = QUESTIONS.map((q, idx) => ({
          question: q,
          transcript: finalTranscripts[idx] || "",
          duration_seconds: recordingDurationsRef.current[idx] || null,
          follow_ups: followUpsByQuestion?.[idx] || [],
        }));

      if (retryContext) {
        const retryResponse = await api.post(
          `/interviews/${retryContext.interviewId}/answers/${retryContext.answerId}/retry`,
          { ...answers[0], difficulty },
        );
        let retryResult = retryResponse.data;
        let retryRecordingWarning = '';
        const retryRecording = recordingsRef.current[0];
        if (retryRecording) {
          try {
            const formData = new FormData();
            formData.append('recording', retryRecording, `answer-${retryContext.answerId}.webm`);
            const retryAudio = audioRecordingsRef.current[0];
            if (retryAudio) {
              formData.append('audio_recording', retryAudio, `answer-${retryContext.answerId}.webm`);
            }
            formData.append('analyze_visual', String(analyzeVisual));
            const recordingResponse = await api.post(
              `/interviews/${retryContext.interviewId}/answers/${retryContext.answerId}/recording`,
              formData,
            );
            if (recordingResponse.data.retry_comparison) {
              retryResult = { ...retryResult, ...recordingResponse.data.retry_comparison };
            }
          } catch {
            retryRecordingWarning = 'Your retry feedback was saved, but its video recording could not be saved.';
          }
        } else {
          retryRecordingWarning = 'Your retry feedback was saved, but no camera recording was captured for this attempt.';
        }
        if (stream) stream.getTracks().forEach(track => track.stop());
        navigate(`/results/${retryContext.interviewId}`, {
          state: { retryResult, recordingWarning: retryRecordingWarning },
        });
      } else {
        const res = await api.post('/interviews/', {
          answers,
          difficulty,
          interview_type: interviewType,
          target_role: targetRole,
          experience_level: experienceLevel,
          session_id: sessionId,
          interviewer_mode: interviewerMode,
          interviewer_personality: interviewerPersonality,
        });
        const answerIds: number[] = res.data.answer_ids || [];
        if (answerIds.length !== answers.length) {
          throw new Error(
            'The backend did not return a saved answer ID for every question, so the camera recordings could not be linked. Restart the backend with the latest code and try again.',
          );
        }

        const recordingUploads = Promise.all(answers.map(async (_, index) => {
          try {
            let recording = recordingsRef.current[index];
            if (!recording && sessionId) {
              recording = await getMediaBlob(sessionId, index, 'video');
            }
            if (!recording) return { question: index + 1, status: 'missing' as const };
            const formData = new FormData();
            formData.append('recording', recording, `answer-${answerIds[index]}.webm`);
            let audioRecording = audioRecordingsRef.current[index];
            if (!audioRecording && sessionId) {
              audioRecording = await getMediaBlob(sessionId, index, 'audio');
            }
            if (audioRecording) {
              formData.append('audio_recording', audioRecording, `answer-${answerIds[index]}.webm`);
            }
            formData.append('analyze_visual', String(analyzeVisual));
            await api.post(
              `/interviews/${res.data.id}/answers/${answerIds[index]}/recording`,
              formData,
            );
            return { question: index + 1, status: 'saved' as const };
          } catch (uploadError) {
            console.error(`Could not upload recording for question ${index + 1}.`, uploadError);
            return { question: index + 1, status: 'failed' as const };
          }
        })).then(async (recordingResults) => {
          const unavailableRecordings = recordingResults
            .filter((result) => result.status !== 'saved')
            .map((result) => `Q${result.question}`);
          const recordingWarning = unavailableRecordings.length
            ? `Camera recording could not be saved for ${unavailableRecordings.join(', ')}. Their transcripts and feedback are still available.`
            : '';
          const detail: InterviewRecordingUploadsComplete = {
            interviewId: res.data.id,
            warning: recordingWarning,
          };
          window.dispatchEvent(new CustomEvent(INTERVIEW_RECORDING_UPLOADS_COMPLETE, { detail }));

          if (sessionId && !retryContext) {
            await clearSessionData(sessionId);
          }
        });

        if (stream) stream.getTracks().forEach(track => track.stop());
        navigate(`/results/${res.data.id}`, {
          state: { recordingUploadsPending: true },
        });
        void recordingUploads;
      }
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : 'Unable to submit your interview.');
      setIsSubmitting(false);
    }
  };

  if (error) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] space-y-4 max-w-xl mx-auto text-center px-4">
        <AlertCircle className="w-12 h-12 text-red-500" />
        <h2 className="text-xl font-semibold text-slate-900 dark:text-[#E6F0FF]">{error}</h2>
        <p className="text-sm text-slate-600 dark:text-[#A6B4C8]">
          Your completed answers and recordings have been safely preserved in your browser session.
        </p>
        <div className="flex gap-4 mt-2">
          <button
            onClick={() => {
              setError('');
              void handleSubmitInterview(transcripts);
            }}
            disabled={isSubmitting}
            className="px-4 py-2 bg-brand-600 text-white rounded-lg hover:bg-brand-700 font-medium transition-colors disabled:opacity-50"
          >
            {isSubmitting ? 'Retrying...' : 'Retry Submission'}
          </button>
          <button
            onClick={() => setError('')}
            className="px-4 py-2 bg-slate-200 dark:bg-[#101722]/80 text-slate-800 dark:text-[#E6F0FF] border border-transparent dark:border-[#243247] rounded-lg hover:bg-slate-300 dark:hover:bg-[#1C293B]/75 font-medium transition-colors"
          >
            Review Answers
          </button>
        </div>
      </div>
    );
  }

  const isLastQuestion = currentQIndex === QUESTIONS.length - 1;
  const formatElapsed = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };
  const progressPct = QUESTIONS.length > 0 ? Math.round(((currentQIndex + 1) / QUESTIONS.length) * 100) : 0;

  if (QUESTIONS.length === 0) {
    return (
      <div className="min-h-screen bg-[#F4F6FA] dark:bg-[#05070C] flex items-center justify-center px-4">
        <div className="relative max-w-md w-full rounded-2xl bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-8 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col items-center gap-4 text-center">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-amber-50 dark:bg-amber-950/45 text-amber-700 dark:text-amber-300 border border-amber-200 dark:border-amber-500/30">
            <AlertCircle className="h-6 w-6" />
          </div>
          <h2 className="text-xl font-bold text-[#172033] dark:text-[#E6F0FF]">Generate your interview questions first</h2>
          <p className="text-sm text-[#475569] dark:text-[#A6B4C8]">
            Start from Interview Setup so your interview questions are tailored to your target role, resume, and job description.
          </p>
          <button onClick={() => navigate('/practice')} className="btn-primary mt-2">
            Go to Interview Setup
          </button>
        </div>
      </div>
    );
  }

  const submittingOverlay =
    isSubmitting && !error ? (
      <div
        className="fixed inset-0 z-50 flex items-center justify-center bg-[#F4F6FA]/85 dark:bg-[#05070C]/85 backdrop-blur-md px-4"
        aria-busy="true"
      >
        <div className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md p-8 shadow-xl max-w-sm w-full">
          <LoaderOne
            size="lg"
            label="Analyzing your interview performance"
            sublabel="Evaluating your transcripts against the 4-dimension coaching rubric..."
          />
        </div>
      </div>
    ) : null;

  if (interviewerMode === 'ai_interviewer' && !retryContext) {
    return (
      <>
        {submittingOverlay}
        <AIInterviewerSession
        questions={QUESTIONS}
        targetRole={targetRole}
        experienceLevel={experienceLevel}
        interviewType={interviewType}
        personality={interviewerPersonality}
        videoRef={videoRef}
        stream={stream}
        cameraEnabled={cameraEnabled}
        onToggleCamera={handleToggleCamera}
        audioInputs={audioInputs}
        selectedAudioInputId={selectedAudioInputId}
        onSelectAudioInput={setSelectedAudioInputId}
        microphoneLevel={microphoneLevel}
        microphoneSignalDetected={microphoneSignalDetected}
        onTestMicrophone={testMicrophone}
        isRecording={isRecording}
        recordingElapsedSec={recordingElapsedSec}
        liveDisplayTranscript={displayTranscript}
        onStartRecording={() => void startMediaCapture()}
        onStopRecording={stopMediaCapture}
        onCompleteInterview={handleSubmitInterview}
        onEndEarly={() => handleEndEarly()}
        isSubmitting={isSubmitting}
      />
      </>
    );
  }

  return (
    <>
      {submittingOverlay}
      <div className="min-h-screen bg-[#EDF2F8] dark:bg-[#05070C] text-[#172033] dark:text-[#E6F0FF]">
      {/* Distraction-free Top Bar */}
      <header className="sticky top-0 z-30 bg-white dark:bg-[#101722]/80 backdrop-blur-md border-b border-[#DCE3ED] dark:border-[#243247]">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <span className="font-bold text-base text-[#172033] dark:text-[#E6F0FF] tracking-tight truncate">
              {targetRole ? (
                <>
                  <CanvasText text={targetRole} /> Practice Room
                </>
              ) : (
                <>
                  Practice <CanvasText text="Interview Room" />
                </>
              )}
            </span>
            {interviewType && (
              <span className="hidden sm:inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                {interviewType}
              </span>
            )}
            {difficulty && (
              <span className="hidden md:inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8]">
                {difficulty}
              </span>
            )}
          </div>

          <button
            type="button"
            onClick={handleEndEarly}
            className="px-3.5 py-2 rounded-lg border border-red-200 bg-red-50 text-red-700 hover:bg-red-100 text-xs sm:text-sm font-semibold transition-colors shrink-0"
          >
            End Session
          </button>
        </div>

        {/* Question Progress Bar */}
        <div className="h-1 w-full bg-[#DCE4EF]">
          <div
            className="h-full bg-[#3B82F6] transition-[width,background-color] duration-300"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-4 sm:px-6 py-6 sm:py-8 space-y-6">
        {generationWarning && (
          <p role="status" className="rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs sm:text-sm text-amber-900">
            {generationWarning}
          </p>
        )}

        {resumedNotice && (
          <div role="status" className="rounded-xl border border-[#BFDBFE] bg-[#DCE8FA] dark:bg-[#1746A2]/20 p-3.5 text-xs sm:text-sm text-[#1D4ED8] flex justify-between items-center">
            <span>{resumedNotice}</span>
            <button
              type="button"
              onClick={() => setResumedNotice('')}
              className="text-[#2563EB] dark:text-[#7DB2FF] hover:text-[#0D2E1E] text-xs font-semibold underline ml-3 shrink-0"
            >
              Dismiss
            </button>
          </div>
        )}

        {speechWarning && (
          <p role="status" className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-3.5 text-xs sm:text-sm text-[#475569] dark:text-[#A6B4C8]">
            {speechWarning}
          </p>
        )}

        {/* Prominent Question Card */}
        <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-2xl p-6 sm:p-7 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
            <div className="flex items-center gap-3">
              <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-bold bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                Question {currentQIndex + 1} of {QUESTIONS.length}
              </span>
              {transcripts[currentQIndex] && (
                <span className="inline-flex items-center px-2.5 py-1 rounded-full text-xs font-semibold bg-[#3B82F6] text-white">
                  Answer Recorded
                </span>
              )}
            </div>

            {!isRecording && !isSubmitting && QUESTIONS.length > 1 && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setCurrentQIndex((prev) => Math.max(0, prev - 1))}
                  disabled={currentQIndex === 0}
                  className="p-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8] hover:bg-[#EDF2F8] dark:bg-[#172233]/65 disabled:opacity-30"
                  title="Previous Question"
                  aria-label="Previous Question"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={() => setCurrentQIndex((prev) => Math.min(QUESTIONS.length - 1, prev + 1))}
                  disabled={currentQIndex === QUESTIONS.length - 1}
                  className="p-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8] hover:bg-[#EDF2F8] dark:bg-[#172233]/65 disabled:opacity-30"
                  title="Next Question"
                  aria-label="Next Question"
                >
                  <ChevronRight className="w-4 h-4" />
                </button>
              </div>
            )}
          </div>

          <h1 className="text-xl sm:text-2xl font-bold text-[#172033] dark:text-[#E6F0FF] leading-snug">
            {QUESTIONS[currentQIndex]}
          </h1>

          {transcripts[currentQIndex] && !isRecording && (
            <div className="mt-4 p-3.5 bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] rounded-xl text-xs sm:text-sm text-[#334155] dark:text-[#A6B4C8]">
              <span className="font-semibold text-[#172033] dark:text-[#E6F0FF]">Recorded transcript: </span>
              {transcripts[currentQIndex]}
            </div>
          )}
        </section>

        {/* Main Studio Grid: Webcam + Controls */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Webcam Preview */}
          <div className="lg:col-span-8 space-y-3">
            <div className="relative w-full bg-[#172B4D] rounded-2xl overflow-hidden aspect-video shadow-card border border-[#DCE3ED] dark:border-[#243247]">
              <video
                ref={videoRef}
                autoPlay
                muted
                playsInline
                className="w-full h-full object-cover"
              />

              {/* Recording Status & Timer */}
              {isRecording && (
                <div className="absolute top-4 right-4 flex items-center gap-2 bg-red-600 text-white px-3 py-1.5 rounded-full shadow-sm">
                  <span className="w-2 h-2 bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-full animate-pulse" />
                  <span className="text-xs font-bold tracking-wide">
                    REC {formatElapsed(recordingElapsedSec)}
                  </span>
                </div>
              )}

              {/* Live Captions */}
              {isRecording && displayTranscript && (
                <div className="absolute bottom-20 left-1/2 -translate-x-1/2 w-11/12 max-w-xl text-center">
                  <p className="bg-[#172B4D]/80 text-white px-4 py-2 rounded-xl text-sm sm:text-base inline-block backdrop-blur-sm">
                    {displayTranscript}
                  </p>
                </div>
              )}

              {/* Accessible Recording Control Bar */}
              <div className="absolute bottom-4 left-1/2 -translate-x-1/2 flex items-center gap-3 bg-[#172B4D]/85 backdrop-blur px-5 py-2.5 rounded-2xl border border-white/15">
                <button
                  type="button"
                  disabled={isSubmitting || (!isRecording && !microphoneSignalDetected)}
                  onClick={handleToggleRecording}
                  className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-sm font-semibold transition-colors ${
                    isRecording
                      ? 'bg-red-600 hover:bg-red-700 text-white'
                      : 'bg-[#3B82F6] hover:bg-[#1D4ED8] text-white'
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {isSubmitting ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Submitting...</span>
                    </>
                  ) : isRecording ? (
                    <>
                      <Square className="w-4 h-4" />
                      <span>{isLastQuestion ? 'Finish Interview' : 'Finish Answer & Next'}</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-4 h-4" />
                      <span>Start Recording Answer</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            {isSubmitting && (
              <p role="status" className="rounded-xl border border-[#BFDBFE] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 p-4 text-sm font-medium text-[#1D4ED8] dark:text-[#7DB2FF]">
                Preparing your personal coaching report…
              </p>
            )}
          </div>

          {/* Right: Audio Check & Framing Privacy Settings */}
          <aside className="lg:col-span-4 space-y-4">
            <div className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div>
                <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">Microphone Check</h2>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                  Speak a few words to verify your audio signal before recording.
                </p>
              </div>

              <div>
                <label htmlFor="microphone-input" className="mb-1.5 block text-xs font-medium text-[#475569] dark:text-[#A6B4C8]">
                  Input device
                </label>
                <select
                  id="microphone-input"
                  value={selectedAudioInputId}
                  disabled={isRecording || audioInputs.length === 0}
                  onChange={(event) => setSelectedAudioInputId(event.target.value)}
                  className="w-full rounded-lg border border-[#CBD5E1] dark:border-[#243247] p-2 text-xs text-[#172033] dark:text-[#E6F0FF] bg-white dark:bg-[#101722]/80 backdrop-blur-md disabled:bg-[#EDF2F8] dark:bg-[#172233]/65"
                >
                  {audioInputs.map((input) => (
                    <option key={input.deviceId} value={input.deviceId}>{input.label}</option>
                  ))}
                </select>
              </div>

              <div className="space-y-2">
                <div className="flex items-center gap-2.5">
                  <div
                    role="meter"
                    aria-label="Microphone input level"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={microphoneLevel}
                    className="h-2 flex-1 overflow-hidden rounded-full bg-[#DCE4EF]"
                  >
                    <div
                      className={`h-full transition-[width] ${microphoneLevel < 2 ? 'bg-amber-500' : 'bg-[#3B82F6]'}`}
                      style={{ width: `${microphoneLevel}%` }}
                    />
                  </div>
                  <span className={`text-xs font-semibold ${microphoneLevel < 2 ? 'text-amber-700' : 'text-[#2563EB] dark:text-[#7DB2FF]'}`}>
                    {microphoneLevel < 2 ? 'Quiet' : 'Signal OK'}
                  </span>
                </div>

                {!microphoneSignalDetected && (
                  <p role="status" className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-2.5">
                    Click &ldquo;Test microphone&rdquo; and speak briefly to enable recording.
                  </p>
                )}

                <button
                  type="button"
                  onClick={() => void testMicrophone()}
                  disabled={isRecording || !stream}
                  className="w-full btn-secondary py-2 text-xs"
                >
                  Test Microphone
                </button>
              </div>
            </div>

            <label className="relative flex items-start gap-3 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-4 text-xs text-[#475569] dark:text-[#A6B4C8] shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] cursor-pointer">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <input
                type="checkbox"
                checked={analyzeVisual}
                onChange={(event) => setAnalyzeVisual(event.target.checked)}
                className="mt-0.5 accent-[#2563EB]"
              />
              <span>
                <span className="block font-semibold text-[#172033] dark:text-[#E6F0FF]">
                  Check camera framing quality
                </span>
                <span className="block text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-1 leading-relaxed">
                  Checks visibility, lighting, and camera framing for your replay notes. Never affects your interview score.
                </span>
              </span>
            </label>
          </aside>
        </div>
      </main>
      </div>
    </>
  );
}