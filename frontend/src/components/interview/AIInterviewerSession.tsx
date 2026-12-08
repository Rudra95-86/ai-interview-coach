import React, { useEffect, useRef, useState } from 'react';
import {
  Mic,
  Square,
  Volume2,
  VolumeX,
  RotateCcw,
  Pause,
  Play,
  SkipForward,
  Video,
  VideoOff,
  Loader2,
  Send,
  AlertCircle,
  Bot,
  User,
} from 'lucide-react';
import api from '../../lib/api';
import { GlowingEffect } from '../ui/glowing-effect';
import { CanvasText } from '../ui/canvas-text';
import {
  isSpeechSynthesisSupported,
  speakInterviewerText,
  stopInterviewerSpeech,
} from '../../lib/speechSynthesis';

export type ConversationState =
  | 'initializing'
  | 'interviewer_speaking'
  | 'waiting_for_candidate'
  | 'candidate_recording'
  | 'processing_answer'
  | 'interviewer_thinking'
  | 'follow_up_pending'
  | 'next_question'
  | 'interview_paused'
  | 'interview_completed'
  | 'error';

export interface FollowUpTurnRecord {
  question: string;
  transcript: string;
  duration_seconds?: number;
  order: number;
  source: string;
}

interface ConversationMessage {
  id: string;
  sender: 'interviewer' | 'candidate';
  kind: 'greeting' | 'main_question' | 'follow_up' | 'candidate_answer' | 'transition' | 'closing';
  text: string;
  questionNumber?: number;
  followUpOrder?: number;
  fallbackUsed?: boolean;
}

const PERSONALITY_META: Record<
  string,
  { name: string; role: string; greeting: string; closing: string; rate: number }
> = {
  professional: {
    name: 'Morgan',
    role: 'Principal Interviewer · Professional Style',
    greeting:
      'Welcome. I am Morgan, and I will conduct your interview today. I will ask each question, listen to your response, and follow up where helpful.',
    closing:
      'Thank you for completing all questions today. I am now compiling your coaching report.',
    rate: 1.0,
  },
  friendly: {
    name: 'Alex',
    role: 'Talent Partner · Friendly Style',
    greeting:
      "Hi there! I'm Alex. Take a deep breath, treat this like a natural conversation. Let's start with our first question.",
    closing:
      "Great job working through those questions today! I'm putting together your personalized coaching report now.",
    rate: 1.02,
  },
  challenging: {
    name: 'Jordan',
    role: 'Bar Raiser · Challenging Style',
    greeting:
      'Hello, I am Jordan. Today I will probe your reasoning, trade-offs, and measurable outcomes. Let us begin.',
    closing:
      'That concludes our interview questions. Preparing your detailed evaluation now.',
    rate: 1.04,
  },
  technical: {
    name: 'Dr. Patel',
    role: 'Staff Architect · Technical Style',
    greeting:
      'Hello, I am Dr. Patel. I will focus on your technical mechanisms, constraints, and real-world trade-offs. Let us begin.',
    closing:
      'Thank you. I have everything needed to generate your technical coaching report.',
    rate: 1.0,
  },
};

interface AIInterviewerSessionProps {
  questions: string[];
  targetRole: string;
  experienceLevel: string;
  interviewType: string;
  personality: string;
  videoRef: React.RefObject<HTMLVideoElement | null>;
  stream: MediaStream | null;
  cameraEnabled: boolean;
  onToggleCamera: () => void;
  audioInputs: Array<{ deviceId: string; label: string }>;
  selectedAudioInputId: string;
  onSelectAudioInput: (id: string) => void;
  microphoneLevel: number;
  microphoneSignalDetected: boolean;
  onTestMicrophone: () => Promise<void>;
  isRecording: boolean;
  recordingElapsedSec: number;
  liveDisplayTranscript: string;
  onStartRecording: () => void;
  onStopRecording: () => Promise<string>;
  onCompleteInterview: (
    finalTranscripts: string[],
    followUpsByQuestion: Record<number, FollowUpTurnRecord[]>
  ) => Promise<void>;
  onEndEarly: (hasUnanswered: boolean) => void;
  isSubmitting: boolean;
}

export const AIInterviewerSession: React.FC<AIInterviewerSessionProps> = ({
  questions,
  targetRole,
  experienceLevel,
  interviewType,
  personality,
  videoRef,
  stream,
  cameraEnabled,
  onToggleCamera,
  audioInputs,
  selectedAudioInputId,
  onSelectAudioInput,
  microphoneLevel,
  microphoneSignalDetected,
  onTestMicrophone,
  isRecording,
  recordingElapsedSec,
  liveDisplayTranscript,
  onStartRecording,
  onStopRecording,
  onCompleteInterview,
  onEndEarly,
  isSubmitting,
}) => {
  const meta = PERSONALITY_META[personality] || PERSONALITY_META.professional;

  const [convState, setConvState] = useState<ConversationState>('initializing');
  const [currentQIndex, setCurrentQIndex] = useState(0);
  const [activeFollowUpQuestion, setActiveFollowUpQuestion] = useState<string | null>(null);
  const [followUpCount, setFollowUpCount] = useState(0);
  const [muted, setMuted] = useState(false);
  const [speechError, setSpeechError] = useState('');
  const [voiceTestStatus, setVoiceTestStatus] = useState<'idle' | 'speaking' | 'passed' | 'error'>('idle');
  const [activeVoiceName, setActiveVoiceName] = useState<string | null>(null);
  const [fallbackNotice, setFallbackNotice] = useState('');
  const [draftTranscript, setDraftTranscript] = useState('');
  const [statusError, setStatusError] = useState('');
  const [totalElapsedSec, setTotalElapsedSec] = useState(0);
  const [showEndConfirm, setShowEndConfirm] = useState(false);

  const [mainTranscripts, setMainTranscripts] = useState<string[]>(() =>
    new Array(questions.length).fill('')
  );
  const [followUpsByQuestion, setFollowUpsByQuestion] = useState<
    Record<number, FollowUpTurnRecord[]>
  >({});
  const [messages, setMessages] = useState<ConversationMessage[]>([]);

  const cancelSpeechRef = useRef<() => void>(() => {});
  const prePauseStateRef = useRef<ConversationState>('waiting_for_candidate');
  const chatEndRef = useRef<HTMLDivElement>(null);
  const initializedRef = useRef(false);

  // Elapsed session timer (pauses when interview_paused or completed)
  useEffect(() => {
    if (convState === 'interview_paused' || convState === 'interview_completed') return;
    const timer = window.setInterval(() => {
      setTotalElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [convState]);

  // Auto-scroll conversation log
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages]);

  // Cleanup speech on unmount and reset initializedRef so React StrictMode
  // double-mount replays the opening greeting cleanly instead of killing it.
  useEffect(() => {
    return () => {
      cancelSpeechRef.current();
      stopInterviewerSpeech();
      initializedRef.current = false;
    };
  }, []);

  const speakAndThen = (text: string, nextState: ConversationState) => {
    cancelSpeechRef.current();
    setSpeechError('');

    const handle = speakInterviewerText(text, personality, {
      muted,
      rate: meta.rate,
      onStart: (voiceName) => {
        if (voiceName) setActiveVoiceName(voiceName);
        setConvState((prev) => (prev === 'interview_paused' ? prev : 'interviewer_speaking'));
      },
      onEnd: () => {
        setConvState((prev) => (prev === 'interview_paused' ? prev : nextState));
      },
      onError: (reason) => {
        setSpeechError(reason);
        setConvState((prev) => (prev === 'interview_paused' ? prev : nextState));
      },
    });
    cancelSpeechRef.current = handle.cancel;
    if (muted) {
      setConvState(nextState);
    } else if (!handle.supported) {
      setSpeechError('Voice synthesis is unavailable in this browser. Read the prompt below.');
      setConvState(nextState);
    }
  };

  const handleTestVoice = () => {
    if (isRecording || convState === 'interview_paused') return;
    cancelSpeechRef.current();
    setSpeechError('');
    setVoiceTestStatus('speaking');
    const handle = speakInterviewerText(
      'Hello! Welcome to your interview practice session. I will be your interviewer today.',
      personality,
      {
        muted: false,
        rate: meta.rate,
        onStart: (voiceName) => {
          if (voiceName) setActiveVoiceName(voiceName);
          setVoiceTestStatus('speaking');
        },
        onEnd: () => {
          setVoiceTestStatus('passed');
        },
        onError: (reason) => {
          setVoiceTestStatus('error');
          setSpeechError(reason);
        },
      }
    );
    cancelSpeechRef.current = handle.cancel;
  };

  // Start greeting + Question 1 once on mount
  useEffect(() => {
    if (initializedRef.current || questions.length === 0) return;
    initializedRef.current = true;
    const firstQ = questions[0];
    setMessages([
      {
        id: 'greet-0',
        sender: 'interviewer',
        kind: 'greeting',
        text: meta.greeting,
      },
      {
        id: 'q-0',
        sender: 'interviewer',
        kind: 'main_question',
        text: firstQ,
        questionNumber: 1,
      },
    ]);
    speakAndThen(`${meta.greeting} Question 1: ${firstQ}`, 'waiting_for_candidate');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [questions]);

  const currentPromptText = activeFollowUpQuestion || questions[currentQIndex] || '';

  const handleRepeatQuestion = () => {
    if (convState === 'interview_paused' || convState === 'interview_completed') return;
    speakAndThen(currentPromptText, 'waiting_for_candidate');
  };

  const handleToggleMute = () => {
    const nextMuted = !muted;
    setMuted(nextMuted);
    if (nextMuted) {
      cancelSpeechRef.current();
      stopInterviewerSpeech();
      if (convState === 'interviewer_speaking') {
        setConvState('waiting_for_candidate');
      }
    }
  };

  const handlePauseResume = () => {
    if (convState === 'interview_paused') {
      setConvState(prePauseStateRef.current);
      return;
    }
    if (isRecording) return;
    cancelSpeechRef.current();
    stopInterviewerSpeech();
    prePauseStateRef.current =
      convState === 'interviewer_speaking' ? 'waiting_for_candidate' : convState;
    setConvState('interview_paused');
  };

  const handleStartCandidateRecording = () => {
    if (convState === 'interviewer_speaking') {
      cancelSpeechRef.current();
      stopInterviewerSpeech();
    }
    setStatusError('');
    setDraftTranscript('');
    setConvState('candidate_recording');
    onStartRecording();
  };

  const handleStopCandidateRecording = async () => {
    setConvState('processing_answer');
    const captured = await onStopRecording();
    setDraftTranscript(captured.trim());
    setConvState('waiting_for_candidate');
  };

  const handleRetryRecording = () => {
    if (isRecording) return;
    setDraftTranscript('');
    setStatusError('');
    setConvState('waiting_for_candidate');
  };

  const advanceToNextMainQuestion = (
    updatedTranscripts: string[],
    updatedFollowUps: Record<number, FollowUpTurnRecord[]>,
    transitionText?: string
  ) => {
    const nextIdx = currentQIndex + 1;
    if (nextIdx >= questions.length) {
      setMessages((prev) => [
        ...prev,
        {
          id: `close-${Date.now()}`,
          sender: 'interviewer',
          kind: 'closing',
          text: meta.closing,
        },
      ]);
      setConvState('interview_completed');
      void onCompleteInterview(updatedTranscripts, updatedFollowUps);
      return;
    }

    const nextQ = questions[nextIdx];
    const spoken = transitionText ? `${transitionText} Question ${nextIdx + 1}: ${nextQ}` : `Question ${nextIdx + 1}: ${nextQ}`;
    setConvState('next_question');
    setCurrentQIndex(nextIdx);
    setActiveFollowUpQuestion(null);
    setFollowUpCount(0);
    setDraftTranscript('');
    setFallbackNotice('');
    setMessages((prev) => [
      ...prev,
      ...(transitionText
        ? [
            {
              id: `trans-${Date.now()}`,
              sender: 'interviewer' as const,
              kind: 'transition' as const,
              text: transitionText,
            },
          ]
        : []),
      {
        id: `q-${nextIdx}-${Date.now()}`,
        sender: 'interviewer',
        kind: 'main_question',
        text: nextQ,
        questionNumber: nextIdx + 1,
      },
    ]);
    speakAndThen(spoken, 'waiting_for_candidate');
  };

  const handleSubmitAnswer = async () => {
    let answerText = draftTranscript.trim();
    if (isRecording) {
      setConvState('processing_answer');
      answerText = (await onStopRecording()).trim();
      setDraftTranscript(answerText);
    }

    if (!answerText) {
      setStatusError('Please record or type a response before submitting, or click Skip Question.');
      setConvState('waiting_for_candidate');
      return;
    }

    setStatusError('');
    setFallbackNotice('');

    // Save main or follow-up response
    let nextMainTranscripts = mainTranscripts;
    let nextFollowUps = followUpsByQuestion;

    if (!activeFollowUpQuestion) {
      nextMainTranscripts = [...mainTranscripts];
      nextMainTranscripts[currentQIndex] = answerText;
      setMainTranscripts(nextMainTranscripts);
    } else {
      const existing = followUpsByQuestion[currentQIndex] || [];
      const newTurn: FollowUpTurnRecord = {
        question: activeFollowUpQuestion,
        transcript: answerText,
        duration_seconds: recordingElapsedSec || undefined,
        order: existing.length + 1,
        source: fallbackNotice ? 'fallback' : 'ai',
      };
      nextFollowUps = {
        ...followUpsByQuestion,
        [currentQIndex]: [...existing, newTurn],
      };
      setFollowUpsByQuestion(nextFollowUps);
    }

    setMessages((prev) => [
      ...prev,
      {
        id: `cand-${Date.now()}`,
        sender: 'candidate',
        kind: 'candidate_answer',
        text: answerText,
        questionNumber: currentQIndex + 1,
        followUpOrder: activeFollowUpQuestion ? followUpCount : undefined,
      },
    ]);
    setDraftTranscript('');

    // Check if follow-up limit already reached (max 2 per main question)
    if (followUpCount >= 2) {
      advanceToNextMainQuestion(nextMainTranscripts, nextFollowUps);
      return;
    }

    setConvState('interviewer_thinking');
    try {
      const prevFUs = (nextFollowUps[currentQIndex] || []).map((f) => ({
        question: f.question,
        answer: f.transcript,
      }));
      const res = await api.post('/interviews/follow-up', {
        question: questions[currentQIndex],
        transcript: answerText,
        previous_follow_ups: prevFUs,
        follow_up_count: followUpCount,
        max_follow_ups: 2,
        target_role: targetRole,
        interview_type: interviewType,
        experience_level: experienceLevel,
        personality,
      });

      const data = res.data || {};
      if (data.fallback_used) {
        setFallbackNotice('Using local interviewer follow-up guidance while AI service is unavailable.');
      }

      if (data.should_follow_up && data.follow_up_question) {
        const nextOrder = followUpCount + 1;
        setFollowUpCount(nextOrder);
        setActiveFollowUpQuestion(data.follow_up_question);
        setConvState('follow_up_pending');

        const ack = data.acknowledgment ? `${data.acknowledgment} ` : '';
        setMessages((prev) => [
          ...prev,
          {
            id: `fu-${currentQIndex}-${nextOrder}-${Date.now()}`,
            sender: 'interviewer',
            kind: 'follow_up',
            text: `${ack}${data.follow_up_question}`,
            questionNumber: currentQIndex + 1,
            followUpOrder: nextOrder,
            fallbackUsed: Boolean(data.fallback_used),
          },
        ]);
        speakAndThen(`${ack}${data.follow_up_question}`, 'waiting_for_candidate');
      } else {
        advanceToNextMainQuestion(
          nextMainTranscripts,
          nextFollowUps,
          data.acknowledgment || undefined
        );
      }
    } catch {
      setFallbackNotice('Follow-up service unavailable; moving to the next question.');
      advanceToNextMainQuestion(nextMainTranscripts, nextFollowUps);
    }
  };

  const handleSkipQuestion = () => {
    if (isRecording || isSubmitting) return;
    cancelSpeechRef.current();
    stopInterviewerSpeech();
    advanceToNextMainQuestion(mainTranscripts, followUpsByQuestion);
  };

  const unansweredCount = mainTranscripts.filter((t) => !t.trim()).length;

  const formatTime = (sec: number) => {
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  };

  const stateLabel: Record<ConversationState, string> = {
    initializing: 'Preparing Interviewer…',
    interviewer_speaking: `${meta.name} is speaking`,
    waiting_for_candidate: 'Listening: Ready for your answer',
    candidate_recording: 'Recording your response',
    processing_answer: 'Processing response…',
    interviewer_thinking: `${meta.name} is reviewing your answer…`,
    follow_up_pending: 'Follow-up question',
    next_question: 'Moving to next question…',
    interview_paused: 'Interview paused',
    interview_completed: 'Interview completed',
    error: 'Attention needed',
  };

  return (
    <div className="min-h-screen bg-[#EDF2F8] dark:bg-[#05070C] text-[#172033] dark:text-[#E6F0FF]">
      {/* Interview Header */}
      <header className="sticky top-0 z-30 bg-white/95 dark:bg-[#101722]/90 backdrop-blur-md border-b border-[#DCE3ED] dark:border-[#243247]">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="font-bold text-sm sm:text-base text-[#172033] dark:text-[#E6F0FF] truncate">
              <CanvasText text={targetRole || 'Mock'} /> Interview
            </span>
            {experienceLevel && (
              <span className="hidden md:inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-[#EDF2F8] dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8]">
                {experienceLevel.split(' ')[0]}
              </span>
            )}
            {interviewType && (
              <span className="hidden sm:inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                {interviewType}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 sm:gap-3 shrink-0">
            <span className="text-xs font-semibold text-[#475569] dark:text-[#A6B4C8]">
              Q {currentQIndex + 1}/{questions.length}
              {activeFollowUpQuestion ? ` · Follow-up ${followUpCount}/2` : ''}
            </span>
            <span className="hidden sm:inline-flex text-xs font-mono px-2.5 py-1 rounded-lg bg-[#EDF2F8] dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247]">
              {formatTime(totalElapsedSec)}
            </span>
            <button
              type="button"
              onClick={handlePauseResume}
              disabled={isRecording || isSubmitting}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md text-xs font-semibold hover:bg-[#EDF2F8] disabled:opacity-40"
            >
              {convState === 'interview_paused' ? (
                <>
                  <Play className="w-3.5 h-3.5 text-[#2563EB]" />
                  <span className="hidden sm:inline">Resume</span>
                </>
              ) : (
                <>
                  <Pause className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Pause</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={() =>
                unansweredCount > 0 ? setShowEndConfirm(true) : onEndEarly(false)
              }
              className="px-3 py-1.5 rounded-lg border border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/40 text-red-700 dark:text-red-300 hover:bg-red-100 text-xs font-semibold"
            >
              End Interview
            </button>
          </div>
        </div>
        <div className="h-1 w-full bg-[#DCE4EF] dark:bg-[#1746A2]/20">
          <div
            className="h-full bg-[#3B82F6] transition-[width,background-color] duration-300"
            style={{ width: `${Math.round(((currentQIndex + 1) / questions.length) * 100)}%` }}
          />
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        {(speechError || fallbackNotice || statusError) && (
          <div className="space-y-2">
            {speechError && (
              <div role="status" className="rounded-xl border border-amber-200 bg-amber-50 dark:bg-amber-950/40 dark:border-amber-800/60 p-3 text-xs text-amber-900 dark:text-amber-200 flex items-center justify-between gap-3">
                <span>{speechError}</span>
                <button
                  type="button"
                  onClick={handleRepeatQuestion}
                  className="font-semibold underline shrink-0"
                >
                  Retry Speech
                </button>
              </div>
            )}
            {fallbackNotice && (
              <div role="status" className="rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-3 text-xs text-[#475569] dark:text-[#A6B4C8]">
                {fallbackNotice}
              </div>
            )}
            {statusError && (
              <div role="alert" className="rounded-xl border border-red-200 dark:border-red-500/35 bg-red-50 dark:bg-red-950/40 p-3 text-xs text-red-700 dark:text-red-300 flex items-center gap-2">
                <AlertCircle className="w-4 h-4 shrink-0" />
                <span>{statusError}</span>
              </div>
            )}
          </div>
        )}

        {/* Two Primary Visual Areas: Interviewer + Candidate */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
          {/* A. Interviewer Area */}
          <section className="relative lg:col-span-6 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between space-y-5">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="flex items-start justify-between gap-3">
              <div className="flex items-center gap-3.5">
                <div
                  className={`relative flex h-14 w-14 items-center justify-center rounded-2xl bg-[#3B82F6] text-[#93C5FD] border-2 transition-colors ${
                    convState === 'interviewer_speaking'
                      ? 'border-[#60A5FA] ring-4 ring-[#60A5FA]/20'
                      : 'border-[#1D4ED8]'
                  }`}
                >
                  <Bot className="w-7 h-7" />
                  {convState === 'interviewer_speaking' && (
                    <span className="absolute -bottom-1 -right-1 flex h-4 w-4">
                      <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#60A5FA] opacity-75" />
                      <span className="relative inline-flex rounded-full h-4 w-4 bg-[#3B82F6]" />
                    </span>
                  )}
                </div>
                <div>
                  <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    {meta.name}
                  </h2>
                  <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">{meta.role}</p>
                  <span className="mt-1 inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
                    {convState === 'interviewer_thinking' && (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    )}
                    {stateLabel[convState]}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleTestVoice}
                  disabled={isRecording || convState === 'interview_paused' || voiceTestStatus === 'speaking'}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] px-2.5 py-1.5 text-xs font-semibold hover:opacity-90 disabled:opacity-40"
                >
                  <Volume2 className="w-3.5 h-3.5" />
                  <span>
                    {voiceTestStatus === 'speaking'
                      ? 'Testing Voice…'
                      : voiceTestStatus === 'passed'
                      ? 'Voice OK'
                      : 'Test Interviewer Voice'}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={handleRepeatQuestion}
                  disabled={convState === 'interview_paused' || convState === 'interview_completed'}
                  title="Repeat Question"
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-2.5 py-1.5 text-xs font-semibold hover:bg-[#EEF3FA] disabled:opacity-40"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span className="hidden sm:inline">Repeat</span>
                </button>
                <button
                  type="button"
                  onClick={handleToggleMute}
                  aria-label={muted ? 'Unmute Interviewer' : 'Mute Interviewer'}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-2.5 py-1.5 text-xs font-semibold hover:bg-[#EEF3FA]"
                >
                  {muted ? (
                    <>
                      <VolumeX className="w-3.5 h-3.5 text-amber-600" />
                      <span className="hidden sm:inline">Muted</span>
                    </>
                  ) : (
                    <>
                      <Volume2 className="w-3.5 h-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
                      <span className="hidden sm:inline">Voice On</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-5 space-y-2 flex-1 flex flex-col justify-center">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-[#2563EB] dark:text-[#7DB2FF]">
                <span>
                  {activeFollowUpQuestion
                    ? `Follow-up Question ${followUpCount} of 2`
                    : `Main Question ${currentQIndex + 1} of ${questions.length}`}
                </span>
                {!isSpeechSynthesisSupported() && (
                  <span className="text-amber-700 normal-case">Text-only fallback</span>
                )}
              </div>
              <p className="text-base sm:text-lg font-bold text-[#172033] dark:text-[#E6F0FF] leading-snug">
                {currentPromptText}
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#64748B] dark:text-[#8FA1BA]">
              <span>
                {voiceTestStatus === 'passed' && activeVoiceName
                  ? `Audio verified (${activeVoiceName}).`
                  : convState === 'interviewer_speaking'
                  ? 'Wait for the interviewer to finish, or click Start Recording to reply.'
                  : 'Speak naturally, then review or submit your response.'}
              </span>
              <button
                type="button"
                onClick={handleSkipQuestion}
                disabled={isRecording || isSubmitting || convState === 'interview_completed'}
                className="inline-flex items-center gap-1 font-semibold text-[#475569] dark:text-[#A6B4C8] hover:text-[#2563EB] disabled:opacity-40"
              >
                <span>Skip Question</span>
                <SkipForward className="w-3.5 h-3.5" />
              </button>
            </div>
          </section>

          {/* B. Candidate Area */}
          <section className="relative lg:col-span-6 rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <User className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <span className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                  Candidate Studio
                </span>
              </div>
              <button
                type="button"
                onClick={onToggleCamera}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-2.5 py-1 text-xs font-semibold"
              >
                {cameraEnabled ? (
                  <>
                    <Video className="w-3.5 h-3.5 text-[#2563EB]" />
                    <span>Camera On</span>
                  </>
                ) : (
                  <>
                    <VideoOff className="w-3.5 h-3.5 text-[#64748B]" />
                    <span>Audio Only</span>
                  </>
                )}
              </button>
            </div>

            <div className="relative w-full bg-[#172B4D] rounded-xl overflow-hidden aspect-video border border-[#DCE3ED] dark:border-[#243247]">
              {cameraEnabled ? (
                <video
                  ref={videoRef}
                  autoPlay
                  muted
                  playsInline
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full flex flex-col items-center justify-center text-[#A8C6B5] gap-2">
                  <Mic className="w-8 h-8" />
                  <span className="text-xs font-medium">Audio-only participation active</span>
                </div>
              )}

              {isRecording && (
                <div className="absolute top-3 right-3 flex items-center gap-2 bg-red-600 text-white px-3 py-1 rounded-full text-xs font-bold">
                  <span className="w-2 h-2 bg-white rounded-full animate-pulse" />
                  <span>REC {formatTime(recordingElapsedSec)}</span>
                </div>
              )}

              {isRecording && liveDisplayTranscript && (
                <div className="absolute bottom-3 inset-x-3 text-center">
                  <p className="bg-[#172B4D]/85 text-white px-3 py-1.5 rounded-lg text-xs inline-block backdrop-blur-sm">
                    {liveDisplayTranscript}
                  </p>
                </div>
              )}
            </div>

            {/* Mic level + device selector */}
            <div className="flex flex-wrap items-center gap-2.5 text-xs">
              <select
                aria-label="Microphone input device"
                value={selectedAudioInputId}
                disabled={isRecording || audioInputs.length === 0}
                onChange={(e) => onSelectAudioInput(e.target.value)}
                className="flex-1 min-w-[160px] rounded-lg border border-[#CBD5E1] dark:border-[#243247] px-2.5 py-1.5 text-xs bg-white dark:bg-[#172233]/65"
              >
                {audioInputs.length === 0 ? (
                  <option value="">Default Microphone</option>
                ) : (
                  audioInputs.map((inp) => (
                    <option key={inp.deviceId} value={inp.deviceId}>
                      {inp.label}
                    </option>
                  ))
                )}
              </select>
              <div className="w-24 h-2 rounded-full bg-[#DCE4EF] dark:bg-[#1746A2]/20 overflow-hidden">
                <div
                  className={`h-full transition-[width] ${microphoneLevel < 2 ? 'bg-amber-500' : 'bg-[#3B82F6]'}`}
                  style={{ width: `${microphoneLevel}%` }}
                />
              </div>
              <button
                type="button"
                onClick={() => void onTestMicrophone()}
                disabled={isRecording || !stream}
                className="px-2.5 py-1.5 rounded-lg border border-[#CBD5E1] dark:border-[#243247] font-semibold hover:bg-[#EDF2F8] disabled:opacity-40"
              >
                {microphoneSignalDetected ? 'Mic Ready' : 'Test Mic'}
              </button>
            </div>

            {/* Transcript Review & Controls */}
            <div className="space-y-2">
              <label htmlFor="candidate-draft-transcript" className="block text-xs font-semibold text-[#475569] dark:text-[#A6B4C8]">
                Your Response Transcript (speak or edit before submitting)
              </label>
              <textarea
                id="candidate-draft-transcript"
                rows={3}
                value={isRecording ? liveDisplayTranscript : draftTranscript}
                onChange={(e) => setDraftTranscript(e.target.value)}
                disabled={isRecording || isSubmitting || convState === 'interviewer_thinking'}
                placeholder="Click Start Recording to answer aloud, or review/edit your captured transcript here..."
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 p-3 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
              />

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-2">
                  {!isRecording ? (
                    <button
                      type="button"
                      onClick={handleStartCandidateRecording}
                      disabled={
                        isSubmitting ||
                        convState === 'interviewer_thinking' ||
                        convState === 'interview_paused' ||
                        convState === 'interview_completed'
                      }
                      className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-4 py-2 text-xs sm:text-sm font-semibold disabled:opacity-40"
                    >
                      <Mic className="w-4 h-4" />
                      <span>Start Recording</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void handleStopCandidateRecording()}
                      className="inline-flex items-center gap-2 rounded-xl bg-red-600 hover:bg-red-700 text-white px-4 py-2 text-xs sm:text-sm font-semibold"
                    >
                      <Square className="w-4 h-4" />
                      <span>Stop Recording</span>
                    </button>
                  )}

                  {draftTranscript && !isRecording && (
                    <button
                      type="button"
                      onClick={handleRetryRecording}
                      className="inline-flex items-center gap-1.5 rounded-xl border border-[#CBD5E1] dark:border-[#243247] px-3 py-2 text-xs font-semibold hover:bg-[#EDF2F8]"
                    >
                      <RotateCcw className="w-3.5 h-3.5" />
                      <span>Retry</span>
                    </button>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => void handleSubmitAnswer()}
                  disabled={
                    isSubmitting ||
                    convState === 'interviewer_thinking' ||
                    convState === 'interview_paused' ||
                    convState === 'interview_completed'
                  }
                  className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#1D4ED8] text-white px-4 py-2 text-xs sm:text-sm font-semibold disabled:opacity-40"
                >
                  {convState === 'interviewer_thinking' || isSubmitting ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>{isSubmitting ? 'Saving…' : 'Reviewing…'}</span>
                    </>
                  ) : (
                    <>
                      <Send className="w-4 h-4" />
                      <span>Submit Answer</span>
                    </>
                  )}
                </button>
              </div>
            </div>
          </section>
        </div>

        {/* Conversation Area */}
        <section className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between border-b border-[#DCE3ED] dark:border-[#243247] pb-2.5">
            <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
              Interview Conversation
            </h3>
            <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
              {messages.length} {messages.length === 1 ? 'message' : 'messages'}
            </span>
          </div>

          <div className="max-h-64 overflow-y-auto space-y-2.5 pr-1">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex ${msg.sender === 'candidate' ? 'justify-end' : 'justify-start'}`}
              >
                <div
                  className={`max-w-[85%] rounded-xl px-4 py-2.5 text-xs sm:text-sm leading-relaxed ${
                    msg.sender === 'candidate'
                      ? 'bg-[#3B82F6] text-white'
                      : msg.kind === 'follow_up'
                      ? 'bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800/50 text-[#172033] dark:text-[#E6F0FF]'
                      : 'bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] text-[#172033] dark:text-[#E6F0FF]'
                  }`}
                >
                  <div className="flex items-center gap-2 text-[10px] font-bold uppercase tracking-wider opacity-75 mb-0.5">
                    <span>
                      {msg.sender === 'candidate'
                        ? 'You'
                        : msg.kind === 'follow_up'
                        ? `${meta.name} · Follow-up ${msg.followUpOrder || ''}`
                        : msg.questionNumber
                        ? `${meta.name} · Question ${msg.questionNumber}`
                        : meta.name}
                    </span>
                    {msg.fallbackUsed && <span>(Local fallback)</span>}
                  </div>
                  <p>{msg.text}</p>
                </div>
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>
        </section>
      </main>

      {/* Confirm End Interview Modal when unanswered questions remain */}
      {showEndConfirm && (
        <div className="fixed inset-0 z-50 bg-[#172B4D]/50 backdrop-blur-[1px] flex items-center justify-center p-4">
          <div className="bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-2xl max-w-md w-full p-6 shadow-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
            <h3 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              End Interview Early?
            </h3>
            <p className="text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              You still have {unansweredCount} unanswered{' '}
              {unansweredCount === 1 ? 'question' : 'questions'}. Ending now will return to your Interview History without generating a completed coaching report.
            </p>
            <div className="flex justify-end gap-3">
              <button
                type="button"
                onClick={() => setShowEndConfirm(false)}
                className="btn-secondary text-xs"
              >
                Continue Interview
              </button>
              <button
                type="button"
                onClick={() => onEndEarly(true)}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold"
              >
                End Session
              </button>
            </div>
          </div>
        </div>
      )}

    </div>
  );
};

