import { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { ChevronDown, Copy, CheckCircle2, FileText } from 'lucide-react';
import api from '../../lib/api';
import { useAuth, type NotificationPreferences } from '../../context/AuthContext';
import { GlowingEffect } from '../ui/glowing-effect';

const DEFAULT_NOTIFICATIONS: Required<NotificationPreferences> = {
  in_app_interview_reminders: true,
  in_app_training_reminders: true,
  in_app_weekly_summaries: true,
  in_app_product_updates: false,
  email_notifications: false,
};

const FAQ_ITEMS = [
  {
    q: 'How are my interview answers scored?',
    a: 'Answers are evaluated using a deterministic weighted rubric: Substance (35%), Relevance (25%), Supporting Detail (25%), and Clarity (15%). Camera observations do not affect your score.',
  },
  {
    q: 'Can I edit a transcript if speech-to-text misheard a technical term?',
    a: 'Yes. Open any completed session in Interview Results, edit the transcript directly under Question-by-Question Coaching, and re-evaluate your answer.',
  },
  {
    q: 'Why does the browser ask for microphone and camera permissions?',
    a: 'Your microphone captures spoken answers for transcription and speech metrics, while the camera provides optional non-evaluative framing feedback.',
  },
];

export function NotificationsSection() {
  const { user, updateUserState } = useAuth();
  const [prefs, setPrefs] = useState<Required<NotificationPreferences>>({
    ...DEFAULT_NOTIFICATIONS,
    ...(user?.preferences?.notifications || {}),
  });
  const [savedNotice, setSavedNotice] = useState('');

  useEffect(() => {
    if (user?.preferences?.notifications) {
      setPrefs({ ...DEFAULT_NOTIFICATIONS, ...user.preferences.notifications });
    }
  }, [user?.preferences?.notifications]);

  const toggleNotif = async (key: keyof Required<NotificationPreferences>) => {
    const updated = { ...prefs, [key]: !prefs[key] };
    setPrefs(updated);
    try {
      const res = await api.patch('/auth/preferences', { notifications: updated });
      updateUserState(res.data);
      setSavedNotice('Notification preferences saved.');
      window.setTimeout(() => setSavedNotice(''), 2500);
    } catch {
      // Non-blocking
    }
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      {/* In-App Notifications */}
      <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
            In-App Notifications
          </h2>
          {savedNotice && (
            <span role="status" className="text-[11px] font-semibold text-emerald-600 dark:text-emerald-300">
              {savedNotice}
            </span>
          )}
        </div>

        <div className="space-y-2.5">
          {[
            { key: 'in_app_interview_reminders' as const, label: 'Interview Reminders', desc: 'In-studio prompts for scheduled or unfinished practice sessions.' },
            { key: 'in_app_training_reminders' as const, label: 'Training Progress Reminders', desc: 'Suggestions based on your 4-day coaching plan and Weakness Map.' },
            { key: 'in_app_weekly_summaries' as const, label: 'Weekly Performance Summaries', desc: 'Dashboard digest highlighting score trends across sessions.' },
            { key: 'in_app_product_updates' as const, label: 'Product Updates', desc: 'Release notes for new role banks and coaching features.' },
          ].map((item) => (
            <label
              key={item.key}
              className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer"
            >
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">{item.label}</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">{item.desc}</div>
              </div>
              <input
                type="checkbox"
                checked={prefs[item.key]}
                onChange={() => void toggleNotif(item.key)}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>
          ))}
        </div>
      </div>

      {/* Email Channel Preferences */}
      <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
          Email Notification Channel
        </h2>
        <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
          Separate from in-studio alerts. Your email preference is stored on your account for environments with outbound mail configured.
        </p>

        <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 cursor-pointer">
          <div>
            <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Email Notifications</div>
            <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
              Receive summary and reminder emails at {user?.email || 'your account email'}.
            </div>
          </div>
          <input
            type="checkbox"
            checked={prefs.email_notifications}
            onChange={() => void toggleNotif('email_notifications')}
            className="h-4 w-4 accent-[#2563EB]"
          />
        </label>
      </div>
    </div>
  );
}

export function HelpSupportSection() {
  const [openFaq, setOpenFaq] = useState<number | null>(0);
  const [copiedDiag, setCopiedDiag] = useState(false);

  const handleCopyDiagnostics = async () => {
    const summary = [
      `App: AI Interview Coach v0.1.0`,
      `Route: ${window.location.pathname}`,
      `Theme: ${document.documentElement.classList.contains('dark') ? 'dark' : 'light'}`,
      `UserAgent: ${navigator.userAgent}`,
      `Timestamp: ${new Date().toISOString()}`,
    ].join('\n');
    try {
      await navigator.clipboard.writeText(summary);
      setCopiedDiag(true);
      window.setTimeout(() => setCopiedDiag(false), 2500);
    } catch {
      // Ignore clipboard permission errors
    }
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      {/* Help Center & FAQ */}
      <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
          Help Center &amp; Frequently Asked Questions
        </h2>

        <div className="space-y-2.5">
          {FAQ_ITEMS.map((item, idx) => {
            const expanded = openFaq === idx;
            return (
              <div
                key={item.q}
                className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] overflow-hidden"
              >
                <button
                  type="button"
                  onClick={() => setOpenFaq(expanded ? null : idx)}
                  aria-expanded={expanded}
                  className="w-full flex items-center justify-between gap-3 px-4 py-3 text-left text-xs font-bold text-[#172033] dark:text-[#E6F0FF]"
                >
                  <span>{item.q}</span>
                  <ChevronDown className={`w-4 h-4 shrink-0 transition-transform ${expanded ? 'rotate-180' : ''}`} />
                </button>
                {expanded && (
                  <p className="px-4 pb-3.5 text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
                    {item.a}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Support, Diagnostics, Legal & Version */}
      <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
          Diagnostics, Legal &amp; Version
        </h2>

        <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-2.5">
          <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Report a Technical Issue</div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
            Copy environment diagnostics (app version, theme, and browser details without personal data) to include when contacting your platform administrator.
          </p>
          <button type="button" onClick={handleCopyDiagnostics} className="btn-secondary text-xs px-3.5 py-2">
            {copiedDiag ? <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" /> : <Copy className="w-3.5 h-3.5" />}
            <span>{copiedDiag ? 'Diagnostics Copied' : 'Copy Technical Diagnostics'}</span>
          </button>
        </div>

        <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 space-y-2">
          <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Contact Support &amp; Legal</div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
            Operator support contact details are published in the legal notices below once configured for your deployment.
          </p>
          <div className="flex flex-wrap gap-3 pt-1">
            <Link to="/privacy" className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline inline-flex items-center gap-1">
              <FileText className="w-3.5 h-3.5" />
              Privacy Policy
            </Link>
            <Link to="/terms" className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline inline-flex items-center gap-1">
              <FileText className="w-3.5 h-3.5" />
              Terms &amp; Conditions
            </Link>
          </div>
        </div>

        <div className="flex items-center justify-between rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] px-4 py-3 text-xs">
          <span className="font-medium text-[#64748B] dark:text-[#8FA1BA]">Application Version</span>
          <span className="font-mono font-semibold text-[#172033] dark:text-[#E6F0FF]">v0.1.0</span>
        </div>
      </div>
    </div>
  );
}

