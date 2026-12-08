import { Link } from 'react-router-dom';
import { ArrowLeft, Shield, Sun, Moon } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { GlowingEffect } from '../components/ui/glowing-effect';

export default function PrivacyPolicy() {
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
              <Shield className="h-3.5 w-3.5" />
              <span>Privacy Policy (Draft Pending Owner Legal Review)</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
              Privacy Policy
            </h1>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA]">
              Operator: [OWNER TO COMPLETE: Legal Entity / Operator Name] | Contact: [OWNER TO COMPLETE: Privacy Contact Email]
            </p>
          </div>

          <div className="rounded-xl border border-amber-300 dark:border-amber-700/60 bg-amber-50 dark:bg-amber-950/30 p-4 text-xs text-amber-900 dark:text-amber-200 leading-relaxed">
            <strong>Notice for Owner Review:</strong> This policy documents the technical data flows implemented in the application. Before public launch, the operator must fill in the bracketed legal entity, contact email, registered address, and formal retention schedule, and obtain legal review for applicable jurisdictions.
          </div>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">1. Account Information</h2>
            <p>
              When you register and sign in, the application stores your email address and a salted bcrypt hash of your password in its PostgreSQL database. Authentication uses JSON Web Tokens (JWT) stored in your browser&apos;s <code>localStorage</code> alongside your selected interface theme preference (<code>light</code> or <code>dark</code>).
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">2. Interview Transcripts, Scores, and Preparation Inputs</h2>
            <p>
              When you configure and complete a mock interview, the application stores your selected target role, experience level, interview category, optional resume text or job description context, generated questions, speech-to-text transcripts, any manual transcript edits, follow-up responses, rubric scores, and coaching reports in PostgreSQL so you can access your Dashboard, Weakness Map, Interview History, and Results pages.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">3. Audio Recordings, Video Recordings, and Device Permissions</h2>
            <p>
              During a live interview session, your browser may request microphone access to record spoken answers for transcription and playback, and optional camera access for local framing preview and optional video clip upload. Audio and video files uploaded during a session are stored by the backend server&apos;s recording storage. Camera-based observations are non-evaluative and do not affect your interview score.
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">4. Automated Processing and Third-Party Services</h2>
            <p>
              Answer evaluation supports local deterministic rubric heuristics on the backend server. When AI-assisted features (such as question generation, speech transcription, or manual Gemini AI review) are configured and invoked, relevant prompts, transcripts, or audio may be sent to configured third-party AI or speech-processing providers (such as Google Gemini).
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">5. Data Retention and Deletion</h2>
            <p>
              Interview sessions, transcripts, and uploaded recordings remain associated with your account until you delete them. You can permanently delete past interview sessions and their associated recordings from the Interview History page. Formal retention timelines: [OWNER TO COMPLETE: Specify retention period and backup deletion policy].
            </p>
          </section>

          <section className="space-y-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">6. Contact Information</h2>
            <p>
              For privacy inquiries or data requests, contact: [OWNER TO COMPLETE: Contact Email and Registered Address].
            </p>
          </section>
        </div>
      </main>
    </div>
  );
}

