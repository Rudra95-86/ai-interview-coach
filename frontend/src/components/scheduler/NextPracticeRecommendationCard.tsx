import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  CalendarClock,
  CheckCircle2,
  Clock,
  Sparkles,
  AlertCircle,
  Loader2,
  Calendar,
} from 'lucide-react';
import api from '../../lib/api';
import { GlowingEffect } from '../ui/glowing-effect';

interface ScheduledNotificationItem {
  id: number;
  notification_type: string;
  channel: string;
  status: string;
  error_message?: string | null;
}

export interface ScheduledSessionItem {
  id: number;
  source_interview_id?: number | null;
  target_role: string;
  interview_category: string;
  difficulty: string;
  experience_level: string;
  duration_minutes: number;
  focus_areas: string[];
  rationale?: string | null;
  scheduled_at: string;
  timezone: string;
  status: 'scheduled' | 'completed' | 'cancelled';
  notifications?: ScheduledNotificationItem[];
}

export interface RecommendationPayload {
  source_interview_id: number;
  target_role: string;
  experience_level: string;
  interview_category: 'Behavioral' | 'Technical' | 'Mixed';
  difficulty: string;
  duration_minutes: number;
  focus_areas: string[];
  rationale: string;
  suggested_datetime: string | null;
  timezone: string;
  requires_manual_time: boolean;
  smtp_configured?: boolean;
  already_scheduled_session?: ScheduledSessionItem | null;
}

function toLocalDateInputValue(iso?: string | null): string {
  const base = iso ? new Date(iso) : new Date(Date.now() + 24 * 60 * 60 * 1000);
  if (Number.isNaN(base.getTime())) return '';
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${base.getFullYear()}-${pad(base.getMonth() + 1)}-${pad(base.getDate())}T${pad(base.getHours())}:${pad(base.getMinutes())}`;
}

export function NextPracticeRecommendationCard({ interviewId }: { interviewId: number }) {
  const [rec, setRec] = useState<RecommendationPayload | null>(null);
  const [loading, setLoading] = useState(true);
  const [dismissed, setDismissed] = useState(false);
  const [choosingTime, setChoosingTime] = useState(false);
  const [customLocalDt, setCustomLocalDt] = useState('');
  const [customTz, setCustomTz] = useState(
    () => Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
  );
  const [approving, setApproving] = useState(false);
  const [approvedSession, setApprovedSession] = useState<ScheduledSessionItem | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    const load = async () => {
      setLoading(true);
      try {
        const res = await api.get<RecommendationPayload>(`/scheduler/recommendation/${interviewId}`);
        if (!active) return;
        setRec(res.data);
        if (res.data.already_scheduled_session) {
          setApprovedSession(res.data.already_scheduled_session);
        }
        setCustomTz(res.data.timezone || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC');
        setCustomLocalDt(toLocalDateInputValue(res.data.suggested_datetime));
        if (res.data.requires_manual_time) {
          setChoosingTime(true);
        }
      } catch {
        // Non-blocking on Results page
      } finally {
        if (active) setLoading(false);
      }
    };
    void load();
    return () => {
      active = false;
    };
  }, [interviewId]);

  if (loading || !rec || dismissed) {
    return null;
  }

  const handleApprove = async () => {
    setError('');
    const targetIso =
      choosingTime || !rec.suggested_datetime
        ? customLocalDt
          ? new Date(customLocalDt).toISOString()
          : ''
        : rec.suggested_datetime;

    if (!targetIso) {
      setError('Please select a future date and time before approving.');
      setChoosingTime(true);
      return;
    }

    setApproving(true);
    try {
      const res = await api.post<ScheduledSessionItem>('/scheduler/sessions', {
        source_interview_id: rec.source_interview_id,
        target_role: rec.target_role,
        interview_category: rec.interview_category,
        difficulty: rec.difficulty,
        experience_level: rec.experience_level,
        duration_minutes: rec.duration_minutes,
        focus_areas: rec.focus_areas,
        rationale: rec.rationale,
        scheduled_at: targetIso,
        timezone: customTz,
        idempotency_key: `interview-${rec.source_interview_id}`,
      });
      setApprovedSession(res.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Could not schedule session. Please verify the date and time.');
    } finally {
      setApproving(false);
    }
  };

  if (approvedSession) {
    const emailNotif = approvedSession.notifications?.find(
      (n) => n.notification_type === 'approval_confirmation' && n.channel === 'email'
    );
    const formatted = new Date(approvedSession.scheduled_at).toLocaleString(undefined, {
      dateStyle: 'medium',
      timeStyle: 'short',
    });

    return (
      <section className="relative rounded-2xl border border-[#2563EB]/40 bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <CheckCircle2 className="w-5 h-5 text-emerald-500" />
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Next Practice Scheduled
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                {approvedSession.target_role} · {approvedSession.interview_category} · {formatted} ({approvedSession.timezone})
              </p>
            </div>
          </div>
          <Link to="/schedule" className="btn-secondary text-xs px-3.5 py-2">
            <Calendar className="w-3.5 h-3.5" />
            <span>Manage in Training Schedule</span>
          </Link>
        </div>

        {emailNotif && (
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
            {emailNotif.status === 'sent'
              ? 'Confirmation email sent. Reminders scheduled 24h and 1h before your session.'
              : emailNotif.status === 'skipped_unconfigured'
              ? 'In-app reminders scheduled. Email delivery is currently unconfigured on this server.'
              : `In-app reminders scheduled. Email notification status: ${emailNotif.status}.`}
          </p>
        )}
      </section>
    );
  }

  const suggestedFormatted = rec.suggested_datetime
    ? new Date(rec.suggested_datetime).toLocaleString(undefined, {
        dateStyle: 'medium',
        timeStyle: 'short',
      })
    : null;

  return (
    <section
      aria-labelledby="next-practice-heading"
      className="relative rounded-2xl border border-[#2563EB]/35 bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4"
    >
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-[11px] font-bold uppercase tracking-wider text-[#2563EB] dark:text-[#7DB2FF] flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            Your Next Practice (Approval Required)
          </p>
          <h2 id="next-practice-heading" className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF] mt-0.5">
            {rec.interview_category} Interview · {rec.target_role}
          </h2>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <span className="px-2.5 py-1 rounded-lg bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] font-semibold">
            {rec.difficulty}
          </span>
          <span className="px-2.5 py-1 rounded-lg bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8] font-semibold inline-flex items-center gap-1">
            <Clock className="w-3.5 h-3.5" />
            {rec.duration_minutes} min
          </span>
        </div>
      </div>

      <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">{rec.rationale}</p>

      <div className="flex flex-wrap gap-2">
        {rec.focus_areas.map((area) => (
          <span
            key={area}
            className="text-[11px] font-medium px-2.5 py-1 rounded-md bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] text-[#172033] dark:text-[#E6F0FF]"
          >
            Focus: {area}
          </span>
        ))}
      </div>

      <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-3">
        {suggestedFormatted && !choosingTime ? (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-[#172033] dark:text-[#E6F0FF] font-semibold">
              <CalendarClock className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
              <span>
                Suggested Slot: {suggestedFormatted} ({rec.timezone})
              </span>
            </div>
            <Link to="/settings" className="text-[11px] text-[#2563EB] dark:text-[#7DB2FF] hover:underline">
              Update availability
            </Link>
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label htmlFor="rec-custom-dt" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                {rec.requires_manual_time
                  ? 'No availability saved — choose a date & time'
                  : 'Choose Date & Time'}
              </label>
              <input
                id="rec-custom-dt"
                type="datetime-local"
                value={customLocalDt}
                onChange={(e) => setCustomLocalDt(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3 py-2 text-xs text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
            <div>
              <label htmlFor="rec-custom-tz" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                Timezone
              </label>
              <input
                id="rec-custom-tz"
                type="text"
                value={customTz}
                onChange={(e) => setCustomTz(e.target.value)}
                className="w-full rounded-lg border border-[#CBD5E1] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3 py-2 text-xs text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
          </div>
        )}
      </div>

      {error && (
        <div role="alert" className="flex items-center gap-2 text-xs text-red-600 dark:text-red-400 font-medium">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2.5 pt-1">
        <button type="button" onClick={handleApprove} disabled={approving} className="btn-primary text-xs px-4 py-2">
          {approving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
          <span>{approving ? 'Scheduling...' : 'Approve Schedule'}</span>
        </button>

        {!choosingTime && (
          <button type="button" onClick={() => setChoosingTime(true)} className="btn-secondary text-xs px-4 py-2">
            Choose Another Time
          </button>
        )}

        <button
          type="button"
          onClick={() => setDismissed(true)}
          className="px-3 py-2 text-xs font-medium text-[#64748B] dark:text-[#8FA1BA] hover:text-[#172033] dark:hover:text-white"
        >
          Not Now
        </button>
      </div>
    </section>
  );
}

