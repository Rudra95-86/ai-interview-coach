import { Link } from 'react-router-dom';
import { ArrowLeft, FileText, Sun, Moon } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { GlowingEffect } from '../components/ui/glowing-effect';

export default function Terms() {
  const { isDark, toggleTheme } = useTheme();

  return (
    <div className="min-h-screen bg-[#F4F6FA] dark:bg-[#05070C] text-[#172033] dark:text-[#E6F0FF] font-sans antialiased transition-colors duration-200">
      <header className="sticky top-0 z-30 border-b border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-sm">
        <div className="mx-auto w-[94%] max-w-4xl h-16 flex items-center justify-between gap-4">
          <Link
            to="/"
            className="inline-flex items-center gap-2 text-sm font-semibold text-[#172033] dark:text-[#E6F0FF] hover:text-[#2563EB] dark:hover:text-[#60A5FA] transition-colors"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Home</span>
          </Link>
          <button
            type="button"
            onClick={toggleTheme}
            aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3 py-1.5 text-xs font-semibold text-[#475569] dark:text-[#A6B4C8] hover:text-[#172033] dark:hover:text-white cursor-pointer"
          >
            {isDark ? <Sun className="h-4 w-4 text-[#60A5FA]" /> : <Moon className="h-4 w-4 text-[#2563EB]" />}
            <span>{isDark ? 'Light' : 'Dark'}</span>
          </button>
        </div>
      </header>

      <main className="mx-auto w-[94%] max-w-4xl py-10 sm:py-14 space-y-6">
        <div className="relative rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-6 sm:p-8 space-y-6">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="border-b border-[#DCE3ED] dark:border-[#243247] pb-5 space-y-2">
            <div className="inline-flex items-center gap-2 rounded-md bg-[#DCE8FA] dark:bg-[#1746A2]/20 px-2.5 py-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
              <FileText className="h-3.5 w-3.5" />
              <span>Terms and Conditions (Draft Pending Owner Legal Review)</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
              Terms and Conditions
            </h1>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
              Operator: [OWNER TO COMPLETE: Legal Entity / Operator Name] | Governing Law: [OWNER TO COMPLETE: Jurisdiction]
            </p>
          </div>

          <div className="rounded-xl border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/30 p-4 text-xs text-amber-900 dark:text-amber-200 leading-relaxed">
            <strong>Notice for Owner Review:</strong> These terms reflect the current software capabilities and limitations. Complete the bracketed operator, jurisdiction, and contact details and have legal counsel review before commercial launch.
          </div>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">1. Intended Use</h2>
            <p>
              AI Interview Coach is provided as a personal interview preparation and coaching tool for practice, self-assessment, and skill development. It is not a hiring platform, employment agency, or automated recruitment screening tool.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">2. User Responsibilities</h2>
            <p>
              You are responsible for maintaining the confidentiality of your login credentials, ensuring you have permission to upload any resume or job description content you submit, and reviewing speech-to-text transcripts before relying on automated coaching scores.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">3. Limitations of Automated Feedback</h2>
            <p>
              Local deterministic rubric evaluations measure structural signals, concept overlap, and transcript clarity, and cannot independently verify whether technical claims or personal-experience statements are factually accurate. Optional AI-assisted reviews and experimental facial-expression observations are provided for informational practice purposes only and do not constitute professional career guarantees or hiring assessments.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">4. Account &amp; Data Controls</h2>
            <p>
              You may delete individual interview sessions and their associated recordings at any time from your Interview History. Data practices are further described in the{' '}
              <Link to="/privacy" className="text-[#2563EB] dark:text-[#7DB2FF] hover:underline font-medium">
                Privacy Policy
              </Link>.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">5. Governing Law &amp; Contact</h2>
            <p>
              [OWNER TO COMPLETE: Specify governing law, dispute resolution, liability limitations, and support/legal contact email.]
            </p>
          </section>
        </div>
      </main>
    </div>
  );
}

