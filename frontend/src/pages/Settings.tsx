import { useState } from 'react';
import {
  User,
  SlidersHorizontal,
  CalendarClock,
  Mic,
  Sun,
  Shield,
  Bell,
  HelpCircle,
} from 'lucide-react';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';
import ProfileAccountSection from '../components/settings/ProfileAccountSection';
import InterviewPreferencesSection from '../components/settings/InterviewPreferencesSection';
import SchedulingAvailabilitySection from '../components/settings/SchedulingAvailabilitySection';
import AudioVideoSection from '../components/settings/AudioVideoSection';
import AppearanceAccessibilitySection from '../components/settings/AppearanceAccessibilitySection';
import PrivacyDataSection from '../components/settings/PrivacyDataSection';
import { NotificationsSection, HelpSupportSection } from '../components/settings/NotificationsHelpSection';

type SettingsTabId =
  | 'profile'
  | 'interview'
  | 'schedule_prefs'
  | 'audio_video'
  | 'appearance'
  | 'privacy'
  | 'notifications'
  | 'help';

const SETTINGS_SECTIONS: Array<{
  id: SettingsTabId;
  label: string;
  description: string;
  icon: typeof User;
}> = [
    { id: 'profile', label: 'Profile & Account', description: 'Identity, password & account control', icon: User },
    { id: 'interview', label: 'Interview Preferences', description: 'Role, mode & interviewer defaults', icon: SlidersHorizontal },
    { id: 'schedule_prefs', label: 'Schedule & Availability', description: 'Days, windows, timezone & reminders', icon: CalendarClock },
    { id: 'audio_video', label: 'Audio & Video', description: 'Mic, camera & speech language', icon: Mic },
    { id: 'appearance', label: 'Appearance & Accessibility', description: 'Theme, contrast, motion & text scale', icon: Sun },
    { id: 'privacy', label: 'Privacy & Data', description: 'Commitments, exports & deletions', icon: Shield },
    { id: 'notifications', label: 'Notifications', description: 'In-app & email alert preferences', icon: Bell },
    { id: 'help', label: 'Help & Support', description: 'FAQ, diagnostics & legal links', icon: HelpCircle },
  ];

export default function Settings() {
  const [activeTab, setActiveTab] = useState<SettingsTabId>('profile');
  const currentSection = SETTINGS_SECTIONS.find((s) => s.id === activeTab) || SETTINGS_SECTIONS[0];

  return (
    <div className="w-full max-w-7xl space-y-6">
      <div className="border-b border-[#DCE3ED] dark:border-[#243247] pb-5">
        <p className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
          Account &amp; preferences center
        </p>
        <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight mt-1">
          Account &amp; <CanvasText text="Preferences" />
        </h1>
        <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] mt-1">
          Manage your account security, default interview configuration, audio/video devices, accessibility, and data controls.
        </p>
      </div>

      {/* Mobile & Tablet Horizontal Section Tabs */}
      <nav aria-label="Settings sections" className="lg:hidden flex items-center gap-2 overflow-x-auto pb-2">
        {SETTINGS_SECTIONS.map((section) => {
          const Icon = section.icon;
          const isActive = activeTab === section.id;
          return (
            <button
              key={section.id}
              type="button"
              onClick={() => setActiveTab(section.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`shrink-0 inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-semibold border transition-colors ${isActive
                ? 'bg-[#3B82F6] border-[#2563EB] text-white'
                : 'bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md border-[#DCE3ED] dark:border-[#243247] text-[#475569] dark:text-[#A6B4C8]'
                }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{section.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Desktop Two-Part Layout: Sticky Section Nav + Spacious Main Content */}
      <div className="flex flex-col lg:flex-row gap-6 items-start">
        <aside className="hidden lg:block w-64 shrink-0 sticky top-6">
          <nav
            aria-label="Settings sections"
            className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-2.5 shadow-card space-y-1"
          >
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            {SETTINGS_SECTIONS.map((section) => {
              const Icon = section.icon;
              const isActive = activeTab === section.id;
              return (
                <button
                  key={section.id}
                  type="button"
                  onClick={() => setActiveTab(section.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`w-full flex items-start gap-3 rounded-xl px-3 py-2.5 text-left transition-colors ${isActive
                    ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                    : 'text-[#475569] dark:text-[#A6B4C8] hover:bg-[#EDF2F8] dark:hover:bg-[#192B46]/60'
                    }`}
                >
                  <Icon className="w-4 h-4 shrink-0 mt-0.5" />
                  <div className="min-w-0">
                    <div className={`text-xs font-bold ${isActive ? 'text-[#172033] dark:text-[#E6F0FF]' : ''}`}>
                      {section.label}
                    </div>
                    <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA] truncate">
                      {section.description}
                    </div>
                  </div>
                </button>
              );
            })}
          </nav>
        </aside>

        <div className="flex-1 min-w-0 w-full space-y-5">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF]">
                {currentSection.label}
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
                {currentSection.description}
              </p>
            </div>
          </div>

          {activeTab === 'profile' && <ProfileAccountSection />}
          {activeTab === 'interview' && <InterviewPreferencesSection />}
          {activeTab === 'schedule_prefs' && <SchedulingAvailabilitySection />}
          {activeTab === 'audio_video' && <AudioVideoSection />}
          {activeTab === 'appearance' && <AppearanceAccessibilitySection />}
          {activeTab === 'privacy' && (
            <PrivacyDataSection onRequestAccountDeletion={() => setActiveTab('profile')} />
          )}
          {activeTab === 'notifications' && <NotificationsSection />}
          {activeTab === 'help' && <HelpSupportSection />}
        </div>
      </div>
    </div>
  );
}
