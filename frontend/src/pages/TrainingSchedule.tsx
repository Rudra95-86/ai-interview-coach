import { useEffect, useState, useCallback } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  Clock,
  Play,
  RefreshCw,
  XCircle,
  CheckCircle2,
  AlertCircle,
  Bell,
  Loader2,
  SlidersHorizontal,
} from 'lucide-react';
import api from '../lib/api';
import { LoaderOne } from '../components/ui/loader-one';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';
import type {
  RecommendationPayload,
  ScheduledSessionItem,
} from '../components/scheduler/NextPracticeRecommendationCard';

interface SessionsResponse {
  upcoming: ScheduledSessionItem[];
  completed: ScheduledSessionItem[];
  cancelled: ScheduledSessionItem[];
  next_session: ScheduledSessionItem | null;
  recommended_next: RecommendationPayload | null;
  smtp_configured: boolean;
}

function formatLocal(iso: string, tz: string) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      dateStyle: 'medium',
      timeStyle: 'short',
      timeZone: tz || undefined,
    });
  } catch {
    return new Date(iso).toLocaleString();
  }
}

export default function TrainingSchedule() {
  const navigate = useNavigate();
  const [data, setData] = useState<SessionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [statusMsg, setStatusMsg] = useState('');

  const [rescheduleTarget, setRescheduleTarget] = useState<ScheduledSessionItem | null>(null);
  const [newDt, setNewDt] = useState('');
  const [newTz, setNewTz] = useState('');
  const [busyId, setBusyId] = useState<number | null>(null);

  const [recDateTime, setRecDateTime] = useState('');
  const [approvingRec, setApprovingRec] = useState(false);

  const loadSchedule = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await api.get<SessionsResponse>('/scheduler/sessions');
      setData(res.data);
      if (res.data.recommended_next?.suggested_datetime) {
        const d = new Date(res.data.recommended_next.suggested_datetime);
        const pad = (n: number) => String(n).padStart(2, '0');
        setRecDateTime(`${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`);
      } else {
        const d = new Date(Date.now() + 24 * 60 * 60 * 1000);
        const pad = (n: number) => String(n).padStart(2, '0');
        setRecDateTime(`${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`);
      }
    } catch {
      setError('Could not load your training schedule.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSchedule();
  }, [loadSchedule]);

  const handleStartSession = (session: ScheduledSessionItem) => {
    navigate('/practice', {
      state: {
        scheduledSessionId: session.id,
        targetRole: session.target_role,
        interviewType: session.interview_category,
        difficulty: session.difficulty,
        experienceLevel: session.experience_level,
      },
    });
  };

  const handleCancel = async (sessionId: number) => {
    setBusyId(sessionId);
    setStatusMsg('');
    setError('');
    try {
      await api.post(`/scheduler/sessions/${sessionId}/cancel`);
      setStatusMsg('Session cancelled and pending reminders stopped.');
      await loadSchedule();
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Could not cancel session.');
    } finally {
      setBusyId(null);
    }
  };

  const openReschedule = (session: ScheduledSessionItem) => {
    setRescheduleTarget(session);
    const d = new Date(session.scheduled_at);
    const pad = (n: number) => String(n).padStart(2, '0');
    setNewDt(`${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`);
    setNewTz(session.timezone || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC');
  };

  const handleConfirmReschedule = async () => {
    if (!rescheduleTarget || !newDt) return;
    setBusyId(rescheduleTarget.id);
    setError('');
    setStatusMsg('');
    try {
      await api.patch(`/scheduler/sessions/${rescheduleTarget.id}/reschedule`, {
        scheduled_at: new Date(newDt).toISOString(),
        timezone: newTz,
      });
      setRescheduleTarget(null);
      setStatusMsg('Session rescheduled and reminders updated.');
      await loadSchedule();
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Could not reschedule session.');
    } finally {
      setBusyId(null);
    }
  };

  const handleApproveRecommended = async () => {
    const rec = data?.recommended_next;
    if (!rec || !recDateTime) return;
    setApprovingRec(true);
    setError('');
    setStatusMsg('');
    try {
      await api.post('/scheduler/sessions', {
        source_interview_id: rec.source_interview_id,
        target_role: rec.target_role,
        interview_category: rec.interview_category,
        difficulty: rec.difficulty,
        experience_level: rec.experience_level,
        duration_minutes: rec.duration_minutes,
        focus_areas: rec.focus_areas,
        rationale: rec.rationale,
        scheduled_at: new Date(recDateTime).toISOString(),
        timezone: rec.timezone || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
        idempotency_key: `schedule-rec-${rec.source_interview_id}-${recDateTime}`,
      });
      setStatusMsg('Recommended practice session approved and scheduled.');
      await loadSchedule();
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Could not schedule recommended session.');
    } finally {
      setApprovingRec(false);
    }
  };

  return (
    <div className="w-full max-w-7xl space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DCE3ED] dark:border-[#243247] pb-5">
        <div>
          <p className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
            Structured practice planner
          </p>
          <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight mt-1">
            Training <CanvasText text="Schedule" />
          </h1>
          <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] mt-1">
            Review upcoming practice interviews, approve adaptive recommendations, or adjust your schedule.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <Link to="/settings" className="btn-secondary text-xs px-3.5 py-2">
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>Availability Settings</span>
          </Link>
          <Link to="/practice" className="btn-primary text-xs px-4 py-2">
            <Play className="w-3.5 h-3.5" />
            <span>Start Ad-Hoc Practice</span>
          </Link>
        </div>
      </div>

      {statusMsg && (
        <div role="status" className="flex items-center gap-2 rounded-xl px-4 py-3 text-xs font-medium bg-emerald-500/10 border border-emerald-500/30 text-emerald-700 dark:text-emerald-300">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{statusMsg}</span>
        </div>
      )}

      {error && (
        <div role="alert" className="flex items-center gap-2 rounded-xl px-4 py-3 text-xs font-medium bg-red-500/10 border border-red-500/30 text-red-700 dark:text-red-300">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading ? (
        <div className="py-16 flex items-center justify-center">
          <LoaderOne size="md" label="Loading training schedule..." />
        </div>
      ) : (
        <div className="space-y-6">
          {/* Recommended Next Session */}
          {data?.recommended_next && (
            <section className="relative rounded-2xl border border-[#2563EB]/35 bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="text-[11px] font-bold uppercase tracking-wider text-[#2563EB] dark:text-[#7DB2FF]">
                    Recommended Next Session
                  </span>
                  <h2 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF] mt-0.5">
                    {data.recommended_next.interview_category} · {data.recommended_next.target_role} ({data.recommended_next.difficulty})
                  </h2>
                </div>
                <span className="text-xs font-semibold px-2.5 py-1 rounded-lg bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                  {data.recommended_next.duration_minutes} min
                </span>
              </div>
              <p className="text-xs text-[#475569] dark:text-[#A6B4C8]">{data.recommended_next.rationale}</p>
              <div className="flex flex-wrap items-end gap-3 pt-1">
                <div>
                  <label htmlFor="sched-rec-dt" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                    Session Date &amp; Time ({data.recommended_next.timezone})
                  </label>
                  <input
                    id="sched-rec-dt"
                    type="datetime-local"
                    value={recDateTime}
                    onChange={(e) => setRecDateTime(e.target.value)}
                    className="rounded-lg border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-xs text-[#172033] dark:text-[#E6F0FF]"
                  />
                </div>
                <button
                  type="button"
                  onClick={handleApproveRecommended}
                  disabled={approvingRec}
                  className="btn-primary text-xs px-4 py-2"
                >
                  {approvingRec ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5" />}
                  <span>{approvingRec ? 'Approving...' : 'Approve Schedule'}</span>
                </button>
              </div>
            </section>
          )}

          {/* Upcoming Sessions */}
          <section className="space-y-3">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Upcoming Practice Sessions ({data?.upcoming.length || 0})
            </h2>

            {!data?.upcoming.length ? (
              <div className="rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-6 text-xs text-[#64748B] dark:text-[#8FA1BA]">
                No upcoming practice sessions scheduled. Complete an interview to receive an adaptive recommendation, or start an ad-hoc session above.
              </div>
            ) : (
              <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                {data.upcoming.map((session) => {
                  const emailStatus = session.notifications?.find((n) => n.channel === 'email')?.status;
                  return (
                    <div
                      key={session.id}
                      className="relative rounded-2xl bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3"
                    >
                      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
                      <div className="flex items-start justify-between gap-3">
                        <div>
                          <div className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                            {session.interview_category} · {session.target_role}
                          </div>
                          <div className="text-xs text-[#2563EB] dark:text-[#7DB2FF] font-semibold mt-0.5 flex items-center gap-1.5">
                            <Clock className="w-3.5 h-3.5" />
                            <span>
                              {formatLocal(session.scheduled_at, session.timezone)} ({session.timezone}) · {session.duration_minutes} min
                            </span>
                          </div>
                        </div>
                        <span className="text-[11px] font-semibold px-2.5 py-0.5 rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
                          {session.difficulty}
                        </span>
                      </div>

                      {session.focus_areas.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {session.focus_areas.map((f) => (
                            <span
                              key={f}
                              className="text-[11px] px-2 py-0.5 rounded bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8]"
                            >
                              {f}
                            </span>
                          ))}
                        </div>
                      )}

                      <div className="flex items-center gap-1.5 text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                        <Bell className="w-3.5 h-3.5" />
                        <span>
                          {emailStatus === 'sent'
                            ? 'Email confirmation sent; 24h & 1h reminders active'
                            : emailStatus === 'skipped_unconfigured'
                            ? 'In-app reminders active (SMTP unconfigured)'
                            : 'In-app reminders active'}
                        </span>
                      </div>

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <button type="button" onClick={() => handleStartSession(session)} className="btn-primary text-xs px-3.5 py-1.5">
                          <Play className="w-3.5 h-3.5" />
                          <span>Start Session</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => openReschedule(session)}
                          disabled={busyId === session.id}
                          className="btn-secondary text-xs px-3 py-1.5"
                        >
                          <RefreshCw className="w-3.5 h-3.5" />
                          <span>Reschedule</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleCancel(session.id)}
                          disabled={busyId === session.id}
                          className="px-3 py-1.5 rounded-lg border border-red-500/30 text-red-600 dark:text-red-400 hover:bg-red-500/10 text-xs font-semibold inline-flex items-center gap-1"
                        >
                          <XCircle className="w-3.5 h-3.5" />
                          <span>Cancel</span>
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Completed & Cancelled */}
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
            <section className="relative rounded-2xl bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                Completed Scheduled Sessions ({data?.completed.length || 0})
              </h2>
              {!data?.completed.length ? (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">No completed scheduled sessions yet.</p>
              ) : (
                <div className="space-y-2">
                  {data.completed.map((s) => (
                    <div key={s.id} className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] px-3.5 py-2.5 text-xs">
                      <div className="font-semibold text-[#172033] dark:text-[#E6F0FF]">
                        {s.interview_category} · {s.target_role}
                      </div>
                      <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                        {formatLocal(s.scheduled_at, s.timezone)} · {s.difficulty}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <section className="relative rounded-2xl bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <h2 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                Cancelled Sessions ({data?.cancelled.length || 0})
              </h2>
              {!data?.cancelled.length ? (
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">No cancelled sessions.</p>
              ) : (
                <div className="space-y-2">
                  {data.cancelled.map((s) => (
                    <div key={s.id} className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] px-3.5 py-2.5 text-xs">
                      <div className="font-semibold text-[#172033] dark:text-[#E6F0FF]">
                        {s.interview_category} · {s.target_role}
                      </div>
                      <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                        Originally {formatLocal(s.scheduled_at, s.timezone)} · Cancelled
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </div>
        </div>
      )}

      {rescheduleTarget && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="reschedule-title"
          onKeyDown={(e) => {
            if (e.key === 'Escape') setRescheduleTarget(null);
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
        >
          <div className="w-full max-w-md rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-2xl space-y-4">
            <h3 id="reschedule-title" className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Reschedule Practice Session
            </h3>
            <div>
              <label htmlFor="reschedule-dt" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                New Date &amp; Time
              </label>
              <input
                id="reschedule-dt"
                type="datetime-local"
                autoFocus
                value={newDt}
                onChange={(e) => setNewDt(e.target.value)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
            <div>
              <label htmlFor="reschedule-tz" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                Timezone
              </label>
              <input
                id="reschedule-tz"
                type="text"
                value={newTz}
                onChange={(e) => setNewTz(e.target.value)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button type="button" onClick={() => setRescheduleTarget(null)} className="btn-secondary text-xs px-4 py-2">
                Cancel
              </button>
              <button type="button" onClick={handleConfirmReschedule} className="btn-primary text-xs px-4 py-2">
                Save New Time
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

