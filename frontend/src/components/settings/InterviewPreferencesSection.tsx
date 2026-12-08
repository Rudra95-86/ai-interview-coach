import { useState, useEffect } from 'react';
import { Bot, Mic, CheckCircle2, AlertCircle, Loader2 } from 'lucide-react';
import api from '../../lib/api';
import { useAuth } from '../../context/AuthContext';
import RoleAutocomplete from '../RoleAutocomplete';
import { GlowingEffect } from '../ui/glowing-effect';
import {
  DIFFICULTY_LEVELS,
  EXPERIENCE_LEVELS,
  INTERVIEWER_PERSONALITIES,
  INTERVIEW_TYPES,
  type InterviewCategory,
  type InterviewerMode,
  type InterviewerPersonality,
} from '../../lib/interviewConfig';

export default function InterviewPreferencesSection() {
  const { user, updateUserState } = useAuth();
  const prefs = user?.preferences;

  const [preferredRole, setPreferredRole] = useState(prefs?.preferred_role || '');
  const [experienceLevel, setExperienceLevel] = useState(
    prefs?.experience_level || 'Mid-level (3-5 years)'
  );
  const [defaultCategory, setDefaultCategory] = useState<InterviewCategory>(
    prefs?.default_category || 'Technical'
  );
  const [defaultDifficulty, setDefaultDifficulty] = useState(
    prefs?.default_difficulty || 'Medium (Intermediate)'
  );
  const [preferredMode, setPreferredMode] = useState<InterviewerMode>(
    prefs?.preferred_mode || 'ai_interviewer'
  );
  const [preferredPersonality, setPreferredPersonality] = useState<InterviewerPersonality>(
    prefs?.preferred_personality || 'professional'
  );

  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<{ type: 'success' | 'error'; msg: string } | null>(null);

  useEffect(() => {
    if (!prefs) return;
    if (prefs.preferred_role !== undefined && prefs.preferred_role !== null) {
      setPreferredRole(prefs.preferred_role);
    }
    if (prefs.experience_level) setExperienceLevel(prefs.experience_level);
    if (prefs.default_category) setDefaultCategory(prefs.default_category);
    if (prefs.default_difficulty) setDefaultDifficulty(prefs.default_difficulty);
    if (prefs.preferred_mode) setPreferredMode(prefs.preferred_mode);
    if (prefs.preferred_personality) setPreferredPersonality(prefs.preferred_personality);
  }, [prefs]);

  const handleSave = async () => {
    setSaving(true);
    setStatus(null);
    try {
      const res = await api.patch('/auth/preferences', {
        preferred_role: preferredRole.trim() || null,
        experience_level: experienceLevel,
        default_category: defaultCategory,
        default_difficulty: defaultDifficulty,
        preferred_mode: preferredMode,
        preferred_personality: preferredPersonality,
      });
      updateUserState(res.data);
      setStatus({
        type: 'success',
        msg: 'Default interview preferences saved. New Practice sessions will pre-fill these settings.',
      });
    } catch (err: any) {
      setStatus({
        type: 'error',
        msg: err.response?.data?.detail || 'Could not save interview preferences.',
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Role & Experience Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Default Role &amp; Calibration
            </h2>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
              Applied as defaults when starting a Practice session; you can still override them per session.
            </p>
          </div>

          <div>
            <span className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
              Preferred Job Role
            </span>
            <RoleAutocomplete
              value={preferredRole}
              onChange={(val) => setPreferredRole(val)}
            />
          </div>

          <div>
            <span className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-2">
              Experience Level
            </span>
            <div className="grid grid-cols-3 gap-2.5">
              {EXPERIENCE_LEVELS.map((lvl) => (
                <button
                  key={lvl.value}
                  type="button"
                  onClick={() => setExperienceLevel(lvl.value)}
                  aria-pressed={experienceLevel === lvl.value}
                  className={`rounded-xl border p-2.5 text-left transition-colors ${
                    experienceLevel === lvl.value
                      ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#172033] dark:text-[#E6F0FF]'
                      : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 text-[#475569] dark:text-[#A6B4C8]'
                  }`}
                >
                  <div className="text-xs font-bold">{lvl.label}</div>
                  <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">{lvl.sub}</div>
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="pref-category" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
                Default Interview Category
              </label>
              <select
                id="pref-category"
                value={defaultCategory}
                onChange={(e) => setDefaultCategory(e.target.value as InterviewCategory)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
              >
                {INTERVIEW_TYPES.map((t) => (
                  <option key={t.value} value={t.value}>
                    {t.title}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="pref-difficulty" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
                Default Difficulty Level
              </label>
              <select
                id="pref-difficulty"
                value={defaultDifficulty}
                onChange={(e) => setDefaultDifficulty(e.target.value)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
              >
                {DIFFICULTY_LEVELS.map((d) => (
                  <option key={d.value} value={d.value}>
                    {d.label} ({d.sub})
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Mode & Personality Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Preferred Mode &amp; Interviewer Style
            </h2>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
              Choose how mock interviews run and the tone of follow-up questions.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              onClick={() => setPreferredMode('ai_interviewer')}
              aria-pressed={preferredMode === 'ai_interviewer'}
              className={`rounded-xl border p-3.5 text-left transition-colors ${
                preferredMode === 'ai_interviewer'
                  ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65'
              }`}
            >
              <div className="flex items-center gap-2 text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                <Bot className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                AI Interviewer Mode
              </div>
              <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-1">
                Speaks questions aloud and asks dynamic follow-ups.
              </p>
            </button>

            <button
              type="button"
              onClick={() => setPreferredMode('self_paced')}
              aria-pressed={preferredMode === 'self_paced'}
              className={`rounded-xl border p-3.5 text-left transition-colors ${
                preferredMode === 'self_paced'
                  ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65'
              }`}
            >
              <div className="flex items-center gap-2 text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                <Mic className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                Self-Paced Mode
              </div>
              <p className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-1">
                Standard question-by-question recording at your own pace.
              </p>
            </button>
          </div>

          <div>
            <span className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-2">
              Preferred Interviewer Personality
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {INTERVIEWER_PERSONALITIES.map((p) => (
                <button
                  key={p.value}
                  type="button"
                  onClick={() => setPreferredPersonality(p.value)}
                  aria-pressed={preferredPersonality === p.value}
                  className={`rounded-xl border p-3 text-left transition-colors ${
                    preferredPersonality === p.value
                      ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20'
                      : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65'
                  }`}
                >
                  <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">{p.label}</div>
                  <div className="text-[11px] text-[#2563EB] dark:text-[#7DB2FF]">{p.interviewer}</div>
                  <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] mt-0.5">{p.desc}</div>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      {status && (
        <div
          role="status"
          className={`flex items-center gap-2 rounded-xl px-4 py-3 text-xs font-medium border ${
            status.type === 'success'
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
              : 'bg-red-500/10 border-red-500/30 text-red-700 dark:text-red-300'
          }`}
        >
          {status.type === 'success' ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <AlertCircle className="w-4 h-4 shrink-0" />}
          <span>{status.msg}</span>
        </div>
      )}

      <div className="flex justify-end">
        <button type="button" onClick={handleSave} disabled={saving} className="btn-primary text-xs px-5 py-2.5">
          {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
          <span>{saving ? 'Saving Preferences...' : 'Save Interview Preferences'}</span>
        </button>
      </div>
    </div>
  );
}
