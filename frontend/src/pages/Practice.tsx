import { useState } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  User,
  Play,
  Loader2,
  CheckCircle2,
  Clock,
  Mic,
  ListChecks,
  AlertCircle,
  Bot,
  Sparkles,
} from 'lucide-react';
import api from '../lib/api';
import RoleAutocomplete from '../components/RoleAutocomplete';
import { LoaderOne } from '../components/ui/loader-one';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';
import { unlockSpeechSynthesis } from '../lib/speechSynthesis';
import {
  DIFFICULTY_LEVELS,
  EXPERIENCE_LEVELS,
  INTERVIEWER_PERSONALITIES,
  INTERVIEW_TYPES,
  type InterviewerMode,
  type InterviewerPersonality,
} from '../lib/interviewConfig';

export type { InterviewerMode, InterviewerPersonality };

export default function Practice() {
  const navigate = useNavigate();
  const location = useLocation();
  const schedState = (location.state || {}) as {
    targetRole?: string;
    interviewType?: string;
    difficulty?: string;
    experienceLevel?: string;
  };

  const [role, setRole] = useState(() => localStorage.getItem('jobDescription') || '');
  const [targetRole, setTargetRole] = useState(
    () => schedState.targetRole || localStorage.getItem('targetRole') || ''
  );
  const [experienceLevel, setExperienceLevel] = useState(
    () => schedState.experienceLevel || localStorage.getItem('experienceLevel') || 'Mid-level (3-5 years)'
  );
  const [resumeText, setResumeText] = useState(() => localStorage.getItem('resumeText') || '');
  const [interviewType, setInterviewType] = useState(
    () => schedState.interviewType || localStorage.getItem('defaultCategory') || 'Technical'
  );
  const [difficulty, setDifficulty] = useState(
    () => schedState.difficulty || localStorage.getItem('defaultDifficulty') || 'Medium (Intermediate)'
  );
  const [interviewerMode, setInterviewerMode] = useState<InterviewerMode>(
    () => (localStorage.getItem('interviewerMode') as InterviewerMode) || 'ai_interviewer'
  );
  const [interviewerPersonality, setInterviewerPersonality] = useState<InterviewerPersonality>(
    () => (localStorage.getItem('interviewerPersonality') as InterviewerPersonality) || 'professional'
  );

  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');

  const handleLaunch = async () => {
    if (interviewerMode === 'ai_interviewer') {
      unlockSpeechSynthesis();
    }
    setIsLoading(true);
    setError('');

    try {
      if (!role.trim() || !resumeText.trim()) {
        throw new Error('Provide both a job description and resume text before starting.');
      }

      localStorage.setItem('jobDescription', role.trim());
      localStorage.setItem('targetRole', targetRole.trim());
      localStorage.setItem('experienceLevel', experienceLevel);
      localStorage.setItem('difficulty', difficulty);
      localStorage.setItem('interviewType', interviewType);
      localStorage.setItem('resumeText', resumeText.trim());
      localStorage.setItem('interviewerMode', interviewerMode);
      localStorage.setItem('interviewerPersonality', interviewerPersonality);

      const res = await api.post('/interviews/generate-questions', {
        interview_type: interviewType,
        difficulty: difficulty,
        target_role: targetRole.trim(),
        experience_level: experienceLevel,
        job_description: role.trim(),
        resume_text: resumeText.trim(),
      });

      const questions: unknown = res.data?.questions;
      if (
        !Array.isArray(questions) ||
        questions.length !== 10 ||
        !questions.every((question) => typeof question === 'string' && question.trim().length > 0)
      ) {
        throw new Error('The question service did not return a valid set of questions.');
      }

      const warning =
        typeof res.data?.warning === 'string'
          ? res.data.warning
          : res.data?.generation_mode === 'role_question_bank'
            ? `Selected curated questions for ${targetRole.trim() || 'Software Engineer'}.`
            : '';
      localStorage.setItem('interview_questions', JSON.stringify(questions));
      localStorage.setItem('interview_question_warning', warning);

      let sessionId: number | undefined;
      try {
        const sessionRes = await api.post('/interviews/session', {
          target_role: targetRole.trim() || 'Software Engineer',
          experience_level: experienceLevel,
          difficulty: difficulty,
          interview_type: interviewType,
          questions,
          interviewer_mode: interviewerMode,
          interviewer_personality: interviewerPersonality,
        });
        sessionId = sessionRes.data?.session_id;
        if (sessionId) {
          localStorage.setItem('interview_session_id', String(sessionId));
        }
      } catch (sessionErr) {
        console.warn('Session pre-registration non-blocking fallback:', sessionErr);
      }

      navigate('/interview', {
        state: {
          questions,
          sessionId,
          warning,
          difficulty,
          interviewType,
          targetRole: targetRole.trim(),
          experienceLevel,
          interviewerMode,
          interviewerPersonality,
        },
      });
    } catch (err) {
      console.error('Question generation failed.', err);
      setError(
        err instanceof Error
          ? err.message
          : 'Unable to generate interview questions. Please try again.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  const hasContext = Boolean(resumeText.trim() && role.trim());

  return (
    <div className="space-y-6">
      {isLoading && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#F4F6FA]/80 dark:bg-[#05070C]/80 backdrop-blur-md px-4"
          aria-busy="true"
        >
          <div className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md p-8 shadow-xl max-w-sm w-full">
            <LoaderOne
              size="lg"
              label="Preparing your practice session"
              sublabel="Generating tailored interview questions..."
            />
          </div>
        </div>
      )}
      {/* Page Header */}
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4 border-b border-[#DCE3ED] dark:border-[#243247] pb-5">
        <div>
          <p className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
            Practice session setup
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight mt-1">
            Configure Your <CanvasText text="Mock Interview" />
          </h1>
          <p className="text-sm text-[#475569] dark:text-[#A6B4C8] mt-1.5 max-w-2xl">
            Choose your target role, interview format, and background context to generate a tailored practice session.
          </p>
        </div>

        <button
          type="button"
          onClick={handleLaunch}
          disabled={isLoading}
          className="btn-primary px-6 py-3 shrink-0"
        >
          {isLoading ? (
            <>
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Preparing Session...</span>
            </>
          ) : (
            <>
              <Play className="w-4 h-4" />
              <span>Start Practice</span>
            </>
          )}
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/35 p-4 text-sm text-red-700 dark:text-red-300"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Balanced Wide 12-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left 7 Cols: Role, Format, Experience, Difficulty */}
        <div className="lg:col-span-7 space-y-6">
          {/* Role Selection */}
          <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] p-6 space-y-4">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="border-b border-[#DCE3ED] dark:border-[#243247] pb-3">
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">1. Target Role</h2>
            </div>

            <div>
              <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                Search or enter your target role
              </label>
              <RoleAutocomplete
                value={targetRole}
                onChange={setTargetRole}
                placeholder="Search 107 standardized roles (e.g. Software Engineer, Product Manager, Data Scientist)"
              />
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
                Standardized roles pull directly from our curated role question bank; custom titles use contextual question generation.
              </p>
            </div>
          </section>

          {/* Interview Format & Level */}
          <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] p-6 space-y-5">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="border-b border-[#DCE3ED] dark:border-[#243247] pb-3">
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">2. Interview Format &amp; Calibration</h2>
            </div>

            <div>
              <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">
                Interview Mode
              </label>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <button
                  type="button"
                  onClick={() => setInterviewerMode('ai_interviewer')}
                  aria-pressed={interviewerMode === 'ai_interviewer'}
                  className={`text-left p-4 rounded-xl border transition-colors relative ${
                    interviewerMode === 'ai_interviewer'
                      ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 ring-2 ring-[#2563EB]/15'
                      : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#CBD5E1]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span className="inline-flex items-center gap-1.5 text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                      <Bot className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                      AI Interviewer Mode
                    </span>
                    <span className="inline-flex items-center gap-1 text-[10px] font-semibold px-2 py-0.5 rounded-full bg-[#3B82F6] text-white">
                      <Sparkles className="w-2.5 h-2.5" /> Recommended
                    </span>
                  </div>
                  <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-snug">
                    Speaks questions aloud, listens to your answer, and asks relevant follow-ups.
                  </p>
                </button>

                <button
                  type="button"
                  onClick={() => setInterviewerMode('self_paced')}
                  aria-pressed={interviewerMode === 'self_paced'}
                  className={`text-left p-4 rounded-xl border transition-colors ${
                    interviewerMode === 'self_paced'
                      ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 ring-2 ring-[#2563EB]/15'
                      : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#CBD5E1]'
                  }`}
                >
                  <span className="block text-sm font-bold text-[#172033] dark:text-[#E6F0FF] mb-1">
                    Self-Paced Mode
                  </span>
                  <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-snug">
                    Read each prompt on screen, record your response, and advance manually.
                  </p>
                </button>
              </div>
            </div>

            {interviewerMode === 'ai_interviewer' && (
              <div>
                <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">
                  Interviewer Style
                </label>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {INTERVIEWER_PERSONALITIES.map((style) => {
                    const selected = interviewerPersonality === style.value;
                    return (
                      <button
                        key={style.value}
                        type="button"
                        onClick={() => setInterviewerPersonality(style.value)}
                        aria-pressed={selected}
                        className={`text-left p-3 rounded-xl border transition-colors ${
                          selected
                            ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20'
                            : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#CBD5E1]'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span
                            className={`text-xs font-bold ${
                              selected ? 'text-[#2563EB] dark:text-[#7DB2FF]' : 'text-[#172033] dark:text-[#E6F0FF]'
                            }`}
                          >
                            {style.label}
                          </span>
                          <span className="text-[10px] text-[#64748B] dark:text-[#8FA1BA] truncate">
                            {style.interviewer}
                          </span>
                        </div>
                        <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-1">
                          {style.desc}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div>
              <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">
                Interview Category
              </label>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {INTERVIEW_TYPES.map((item) => {
                  const selected = interviewType === item.value;
                  return (
                    <button
                      key={item.value}
                      type="button"
                      onClick={() => setInterviewType(item.value)}
                      className={`text-left p-3.5 rounded-xl border transition-colors ${
                        selected
                          ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20'
                          : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#CBD5E1] dark:border-[#243247]'
                      }`}
                    >
                      <span
                        className={`block text-sm font-bold ${
                          selected ? 'text-[#2563EB] dark:text-[#7DB2FF]' : 'text-[#172033] dark:text-[#E6F0FF]'
                        }`}
                      >
                        {item.title}
                      </span>
                      <span className="block text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1 leading-snug">
                        {item.desc}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 pt-1">
              <div>
                <label className="flex items-center gap-1.5 text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">
                  <User className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" /> Experience Level
                </label>
                <div className="space-y-2">
                  {EXPERIENCE_LEVELS.map((lvl) => {
                    const selected = experienceLevel === lvl.value;
                    return (
                      <button
                        key={lvl.value}
                        type="button"
                        onClick={() => setExperienceLevel(lvl.value)}
                        className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl border text-left transition-colors ${
                          selected
                            ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                            : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 text-[#172033] dark:text-[#E6F0FF] hover:border-[#CBD5E1] dark:border-[#243247]'
                        }`}
                      >
                        <span className="text-sm font-semibold">{lvl.label}</span>
                        <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">{lvl.sub}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div>
                <label className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-2">
                  Question Difficulty
                </label>
                <div className="space-y-2">
                  {DIFFICULTY_LEVELS.map((diff) => {
                    const selected = difficulty === diff.value;
                    return (
                      <button
                        key={diff.value}
                        type="button"
                        onClick={() => setDifficulty(diff.value)}
                        className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl border text-left transition-colors ${
                          selected
                            ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                            : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 text-[#172033] dark:text-[#E6F0FF] hover:border-[#CBD5E1] dark:border-[#243247]'
                        }`}
                      >
                        <span className="text-sm font-semibold">{diff.label}</span>
                        <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">{diff.sub}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>
          </section>

          {/* Format Overview */}
          <section className="bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] p-6">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF] mb-4">
              How This Practice Session Works
            </h2>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-1.5">
                <ListChecks className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <p className="font-bold text-[#172033] dark:text-[#E6F0FF]">Tailored Questions</p>
                <p>One prompt at a time with progress saved after each answer.</p>
              </div>
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-1.5">
                <Mic className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <p className="font-bold text-[#172033] dark:text-[#E6F0FF]">Audio &amp; Optional Video</p>
                <p>Verify your microphone signal before recording; camera framing is non-evaluative.</p>
              </div>
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-1.5">
                <Clock className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                <p className="font-bold text-[#172033] dark:text-[#E6F0FF]">Rubric Coaching Report</p>
                <p>Review evidence-based feedback, edit transcripts, and retry weak answers.</p>
              </div>
            </div>
          </section>
        </div>

        {/* Right 5 Cols: Profile Context & Launch Readiness */}
        <div className="lg:col-span-5 space-y-6">
          <section className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] p-6 space-y-4">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="flex items-center justify-between border-b border-[#DCE3ED] dark:border-[#243247] pb-3">
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">3. Candidate Context</h2>
              <span
                className={`inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-0.5 rounded-full ${
                  hasContext
                    ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                    : 'bg-amber-50 dark:bg-amber-950/45 text-amber-800 dark:text-amber-300 border border-amber-200 dark:border-amber-500/30'
                }`}
              >
                {hasContext ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" /> Ready
                  </>
                ) : (
                  'Required'
                )}
              </span>
            </div>

            <div>
              <label htmlFor="practice-job-description" className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                Target Job Description
              </label>
              <textarea
                id="practice-job-description"
                rows={5}
                value={role}
                onChange={(e) => setRole(e.target.value)}
                placeholder="Paste the job responsibilities and requirements..."
                className="w-full bg-white dark:bg-[#172233]/65 border border-[#CBD5E1] dark:border-[#243247] hover:border-[#94A3B8] dark:hover:border-[#3B5578] rounded-xl p-3 text-sm text-[#172033] dark:text-[#E6F0FF] placeholder:text-[#64748B] dark:placeholder:text-[#8FA1BA] caret-[#2563EB] dark:caret-[#60A5FA] focus:outline-none focus:ring-2 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF] transition-colors"
              />
            </div>

            <div>
              <label htmlFor="practice-resume-summary" className="block text-sm font-medium text-[#172033] dark:text-[#E6F0FF] mb-1.5">
                Your Resume Summary
              </label>
              <textarea
                id="practice-resume-summary"
                rows={6}
                value={resumeText}
                onChange={(e) => setResumeText(e.target.value)}
                placeholder="Paste your resume text or upload a file from Dashboard..."
                className="w-full bg-white dark:bg-[#172233]/65 border border-[#CBD5E1] dark:border-[#243247] hover:border-[#94A3B8] dark:hover:border-[#3B5578] rounded-xl p-3 text-sm text-[#172033] dark:text-[#E6F0FF] placeholder:text-[#64748B] dark:placeholder:text-[#8FA1BA] caret-[#2563EB] dark:caret-[#60A5FA] focus:outline-none focus:ring-2 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF] transition-colors"
              />
            </div>

            <div className="pt-2">
              <button
                type="button"
                onClick={handleLaunch}
                disabled={isLoading}
                className="w-full btn-primary py-3"
              >
                {isLoading ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    <span>Generating Questions...</span>
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4" />
                    <span>Launch Practice Interview</span>
                  </>
                )}
              </button>
              <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] text-center mt-2">
                Practice session · {interviewType} · {experienceLevel.split(' ')[0]}
              </p>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
