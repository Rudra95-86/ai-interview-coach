import { useState } from 'react';
import { Sun, Moon, CheckCircle2 } from 'lucide-react';
import api from '../../lib/api';
import { useAuth } from '../../context/AuthContext';
import { useTheme, type FontSizePreference } from '../../context/ThemeContext';
import { GlowingEffect } from '../ui/glowing-effect';

export default function AppearanceAccessibilitySection() {
  const { updateUserState } = useAuth();
  const {
    theme,
    setTheme,
    reduceMotion,
    setReduceMotion,
    highContrast,
    setHighContrast,
    fontSize,
    setFontSize,
  } = useTheme();
  const [statusMsg, setStatusMsg] = useState('');

  const persistA11y = async (patch: {
    reduce_motion?: boolean;
    high_contrast?: boolean;
    font_size?: FontSizePreference;
  }) => {
    try {
      const res = await api.patch('/auth/preferences', patch);
      updateUserState(res.data);
      setStatusMsg('Accessibility preference saved.');
      window.setTimeout(() => setStatusMsg(''), 2500);
    } catch {
      // Local state still applies immediately
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Theme Switcher Card (Preserved & Updated Copy) */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Appearance &amp; Theme
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                Your preference is saved automatically and applied across every page.
              </p>
            </div>
            <span className="text-xs font-semibold px-2.5 py-1 rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]">
              {theme === 'dark' ? 'Dark Mode' : 'Light Mode'}
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1">
            <button
              type="button"
              onClick={() => setTheme('light')}
              aria-pressed={theme === 'light'}
              className={`text-left rounded-xl border p-4 transition-colors ${
                theme === 'light'
                  ? 'border-[#2563EB] bg-[#DCE8FA]/70 dark:bg-[#1746A2]/20 ring-2 ring-[#2563EB]/20'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#2563EB]/60'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-[#F4F6FA] border border-[#DCE3ED] text-[#2563EB]">
                    <Sun className="w-4 h-4" />
                  </div>
                  <span className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                    Light Mode
                  </span>
                </div>
                {theme === 'light' && (
                  <CheckCircle2 className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                )}
              </div>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-2 leading-relaxed">
                Clean daylight surfaces, Midnight Navy navigation, and Electric Blue highlights.
              </p>
            </button>

            <button
              type="button"
              onClick={() => setTheme('dark')}
              aria-pressed={theme === 'dark'}
              className={`text-left rounded-xl border p-4 transition-colors ${
                theme === 'dark'
                  ? 'border-[#60A5FA] bg-[#172D50]/70 ring-2 ring-[#60A5FA]/25'
                  : 'border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 hover:border-[#60A5FA]/60'
              }`}
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2.5">
                  <div className="p-2 rounded-lg bg-[#080F1E] border border-[#263B57] text-[#60A5FA]">
                    <Moon className="w-4 h-4" />
                  </div>
                  <span className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                    Dark Mode
                  </span>
                </div>
                {theme === 'dark' && (
                  <CheckCircle2 className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                )}
              </div>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-2 leading-relaxed">
                Default Midnight Navy studio with Electric Blue accents and subtle signal particles.
              </p>
            </button>
          </div>
        </div>

        {/* Accessibility Controls Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Accessibility Preferences
            </h2>
            {statusMsg && (
              <span role="status" className="text-[11px] font-semibold text-emerald-600 dark:text-emerald-300">
                {statusMsg}
              </span>
            )}
          </div>

          <div className="space-y-3">
            <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Reduce Animations</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Stops decorative background shaders and minimizes UI transitions.
                </div>
              </div>
              <input
                type="checkbox"
                checked={reduceMotion}
                onChange={(e) => {
                  const next = e.target.checked;
                  setReduceMotion(next);
                  void persistA11y({ reduce_motion: next });
                }}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>

            <label className="flex items-center justify-between gap-4 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 cursor-pointer">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">High Contrast Surfaces</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Strengthens borders and text contrast across cards and inputs.
                </div>
              </div>
              <input
                type="checkbox"
                checked={highContrast}
                onChange={(e) => {
                  const next = e.target.checked;
                  setHighContrast(next);
                  void persistA11y({ high_contrast: next });
                }}
                className="h-4 w-4 accent-[#2563EB]"
              />
            </label>

            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <div className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">Font Size</div>
                <div className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                  Adjusts base text scale across the studio.
                </div>
              </div>
              <div className="inline-flex rounded-lg border border-[#DCE3ED] dark:border-[#243247] overflow-hidden">
                {(['small', 'medium', 'large'] as FontSizePreference[]).map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    onClick={() => {
                      setFontSize(sz);
                      void persistA11y({ font_size: sz });
                    }}
                    aria-pressed={fontSize === sz}
                    className={`px-3 py-1.5 text-xs font-semibold capitalize ${
                      fontSize === sz
                        ? 'bg-[#3B82F6] text-white'
                        : 'bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#475569] dark:text-[#A6B4C8]'
                    }`}
                  >
                    {sz}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Keyboard & Screen-Reader Guidance */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-2">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
            Keyboard Navigation Guidance
          </h3>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
            Use <kbd className="px-1.5 py-0.5 rounded border border-[#CBD5E1] dark:border-[#243247] text-[11px]">Tab</kbd> and{' '}
            <kbd className="px-1.5 py-0.5 rounded border border-[#CBD5E1] dark:border-[#243247] text-[11px]">Shift+Tab</kbd> to move between interactive controls. In role search dropdowns, use{' '}
            <kbd className="px-1.5 py-0.5 rounded border border-[#CBD5E1] dark:border-[#243247] text-[11px]">Arrow</kbd> keys,{' '}
            <kbd className="px-1.5 py-0.5 rounded border border-[#CBD5E1] dark:border-[#243247] text-[11px]">Enter</kbd>, and{' '}
            <kbd className="px-1.5 py-0.5 rounded border border-[#CBD5E1] dark:border-[#243247] text-[11px]">Escape</kbd>.
          </p>
        </div>

        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-2">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
            Screen-Reader Support Information
          </h3>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
            Pages expose semantic landmarks (<code className="text-[11px]">&lt;main&gt;</code>, <code className="text-[11px]">&lt;nav&gt;</code>), labeled form controls, and live status regions for save and validation updates. Decorative backgrounds are hidden from assistive technologies.
          </p>
        </div>
      </div>
    </div>
  );
}

