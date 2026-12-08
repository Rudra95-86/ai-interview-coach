import { useState, useEffect } from 'react';
import { CheckCircle2, AlertCircle, Loader2 } from 'lucide-react';
import api from '../../lib/api';
import { useAuth, type SchedulingAvailabilityPreferences } from '../../context/AuthContext';
import { GlowingEffect } from '../ui/glowing-effect';

const DAYS: Array<'Mon' | 'Tue' | 'Wed' | 'Thu' | 'Fri' | 'Sat' | 'Sun'> = [
  'Mon',
  'Tue',
  'Wed',
  'Thu',
  'Fri',
  'Sat',
  'Sun',
];

const TIME_WINDOWS = [
  { value: '07:00-09:00', label: 'Morning (07:00 – 09:00)' },
  { value: '12:00-14:00', label: 'Midday (12:00 – 14:00)' },
  { value: '18:00-20:00', label: 'Evening (18:00 – 20:00)' },
  { value: '20:00-22:00', label: 'Night (20:00 – 22:00)' },
];

const COMMON_TIMEZONES = Array.from(
  new Set([
    Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
    'UTC',
    'America/New_York',
    'America/Chicago',
    'America/Denver',
    'America/Los_Angeles',
    'Europe/London',
    'Europe/Berlin',
    'Asia/Kolkata',
    'Asia/Singapore',
    'Asia/Tokyo',
    'Australia/Sydney',
  ])
);

export default function SchedulingAvailabilitySection() {
  const { user, updateUserState } = useAuth();
  const avail = user?.preferences?.availability;

  const [preferredDays, setPreferredDays] = useState<string[]>(avail?.preferred_days || []);
  const [timeWindows, setTimeWindows] = useState<string[]>(avail?.time_windows || []);
  const [duration, setDuration] = useState<number>(avail?.preferred_duration_minutes || 30);
  const [timezone, setTimezone] = useState<string>(
    avail?.timezone || Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
  );
  const [reminder24h, setReminder24h] = useState<boolean>(avail?.reminder_24h ?? true);
  const [reminder1h, setReminder1h] = useState<boolean>(avail?.reminder_1h ?? true);
  const [emailReminders, setEmailReminders] = useState<boolean>(avail?.email_reminders ?? true);

  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState<{ type: 'success' | 'error'; msg: string } | null>(null);

  useEffect(() => {
    if (!avail) return;
    setPreferredDays(avail.preferred_days || []);
    setTimeWindows(avail.time_windows || []);
    if (avail.preferred_duration_minutes) setDuration(avail.preferred_duration_minutes);
    if (avail.timezone) setTimezone(avail.timezone);
    if (avail.reminder_24h !== undefined) setReminder24h(avail.reminder_24h);
    if (avail.reminder_1h !== undefined) setReminder1h(avail.reminder_1h);
    if (avail.email_reminders !== undefined) setEmailReminders(avail.email_reminders);
  }, [avail]);

  const toggleDay = (day: string) => {
    setPreferredDays((prev) =>
      prev.includes(day) ? prev.filter((d) => d !== day) : [...prev, day]
    );
  };

  const toggleWindow = (win: string) => {
    setTimeWindows((prev) =>
      prev.includes(win) ? prev.filter((w) => w !== win) : [...prev, win]
    );
  };

  const handleSave = async () => {
    setSaving(true);
    setStatus(null);
    const payload: SchedulingAvailabilityPreferences = {
      preferred_days: preferredDays,
      time_windows: timeWindows,
      preferred_duration_minutes: duration,
      timezone: timezone.trim() || 'UTC',
      reminder_24h: reminder24h,
      reminder_1h: reminder1h,
      email_reminders: emailReminders,
    };
    try {
      const res = await api.patch('/auth/preferences', { availability: payload });
      updateUserState(res.data);
      setStatus({ type: 'success', msg: 'Training schedule availability and reminders saved.' });
    } catch (err: any) {
      setStatus({
        type: 'error',
        msg: err.response?.data?.detail || 'Could not save scheduling preferences.',
      });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Availability Windows Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Practice Availability &amp; Timezone
            </h2>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
              Used only to propose convenient practice slots for your approval. Daylight-saving transitions are handled automatically.
            </p>
          </div>

          <div>
            <span className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-2">
              Preferred Practice Days
            </span>
            <div className="flex flex-wrap gap-2">
              {DAYS.map((day) => {
                const active = preferredDays.includes(day);
                return (
                  <button
                    key={day}
                    type="button"
                    onClick={() => toggleDay(day)}
                    aria-pressed={active}
                    className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                      active
                        ? 'bg-[#3B82F6] border-[#2563EB] text-white'
                        : 'bg-[#EDF2F8] dark:bg-[#172233]/65 border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8]'
                    }`}
                  >
                    {day}
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <span className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-2">
              Available Time Windows
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {TIME_WINDOWS.map((win) => {
                const active = timeWindows.includes(win.value);
                return (
                  <button
                    key={win.value}
                    type="button"
                    onClick={() => toggleWindow(win.value)}
                    aria-pressed={active}
                    className={`px-3 py-2 rounded-xl text-left text-xs font-semibold border transition-colors ${
                      active
                        ? 'border-[#2563EB] bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#172033] dark:text-[#E6F0FF]'
                        : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 text-[#475569] dark:text-[#A6B4C8]'
                    }`}
                  >
                    {win.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="sched-duration" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
                Preferred Session Duration
              </label>
              <select
                id="sched-duration"
                value={duration}
                onChange={(e) => setDuration(Number(e.target.value))}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              >
                <option value={20}>20 minutes</option>
                <option value={30}>30 minutes</option>
                <option value={45}>45 minutes</option>
                <option value={60}>60 minutes</option>
              </select>
            </div>

            <div>
              <label htmlFor="sched-tz" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
                Timezone (IANA)
              </label>
              <select
                id="sched-tz"
                value={timezone}
                onChange={(e) => setTimezone(e.target.value)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              >
                {COMMON_TIMEZONES.map((tz) => (
                  <option key={tz} value={tz}>
                    {tz}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Reminders Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            Session Reminder Preferences
          </h2>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
            Reminders are scheduled only after you explicitly approve a practice session.
          </p>

          <div className="space-y-3">
            <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">24-Hour Reminder</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Send a reminder 24 hours before your scheduled practice session.
                </div>
              </div>
              <input
                type="checkbox"
                checked={reminder24h}
                onChange={(e) => setReminder24h(e.target.checked)}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>

            <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">1-Hour Reminder</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Send a reminder 1 hour before your session starts.
                </div>
              </div>
              <input
                type="checkbox"
                checked={reminder1h}
                onChange={(e) => setReminder1h(e.target.checked)}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>

            <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Email Reminders</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Send application confirmation and reminder emails (requires server SMTP configuration).
                </div>
              </div>
              <input
                type="checkbox"
                checked={emailReminders}
                onChange={(e) => setEmailReminders(e.target.checked)}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>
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
          <span>{saving ? 'Saving...' : 'Save Schedule Preferences'}</span>
        </button>
      </div>
    </div>
  );
}

