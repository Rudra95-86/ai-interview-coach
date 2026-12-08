import { useState } from 'react';
import { Link } from 'react-router-dom';
import { CanvasText } from '../components/ui/canvas-text';
import { GlowingEffect } from '../components/ui/glowing-effect';
import {
  Sprout,
  Menu,
  X,
  ArrowRight,
  Briefcase,
  MessageSquareText,
  Target,
  History,
  Mic,
  Compass,
  CheckCircle2,
  LayoutDashboard,
  Sun,
  Moon,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useTheme } from '../context/ThemeContext';
import { Sparkles } from '../components/background/Sparkles';

const FEATURES = [
  {
    icon: Briefcase,
    title: 'Role-Based Interview Practice',
    description:
      'Prepare across 107+ job roles, experience levels, and technical or behavioral tracks.',
  },
  {
    icon: Mic,
    title: 'Speech Transcription',
    description:
      'Speak your answers aloud with live audio capture, transcription review, and editing.',
  },
  {
    icon: MessageSquareText,
    title: 'Answer Evaluation',
    description:
      'Every response is scored across Substance (35%), Relevance (25%), Supporting Detail (25%), and Clarity (15%).',
  },
  {
    icon: Compass,
    title: 'Personalised Coaching',
    description:
      'Receive question-by-question feedback, STAR coaching, and a 4-day training plan.',
  },
  {
    icon: Target,
    title: 'Strength & Weakness Tracking',
    description:
      'Use the Weakness Map to pinpoint recurring skill gaps and focus your next session.',
  },
  {
    icon: History,
    title: 'Interview History & Progress',
    description:
      'Revisit past sessions, compare attempts, and track measurable progress over time.',
  },
];

const HOW_IT_WORKS = [
  {
    step: '01',
    title: 'Choose your target role and interview preferences.',
    description:
      'Select your target job role, experience level, and interview focus, technical, behavioral, or mixed.',
  },
  {
    step: '02',
    title: 'Attend an interactive mock interview.',
    description:
      'Answer questions aloud with an AI interviewer that listens, responds, and asks contextual follow-ups.',
  },
  {
    step: '03',
    title: 'Review your coaching report and improve.',
    description:
      'Inspect weighted rubric scores, transcript diagnostics, STAR coaching, and a structured training plan.',
  },
];

const HERO_INDICATORS = [
  'Role-based interview practice',
  'Interactive AI interviewer',
  'Personalised coaching feedback',
];

export default function Landing() {
  const { token } = useAuth();
  const { isDark, toggleTheme } = useTheme();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const scrollToSection = (id: string) => {
    setMobileMenuOpen(false);
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const primaryDestination = token ? '/dashboard' : '/register';

  return (
    <div className="relative min-h-screen bg-[#F4F6FA] dark:bg-black text-[#172033] dark:text-[#E6F0FF] font-sans antialiased overflow-x-hidden transition-colors duration-200">
      {/* Full-Page Fixed Animated Sparkles Background */}
      <Sparkles
        background={isDark ? '#000000' : '#F4F7FC'}
        color={isDark ? '#E2E8F0' : '#2563EB'}
        density={isDark ? 1.15 : 0.65}
        size={isDark ? 1.15 : 1.0}
        speed={1.6}
        particleSpeed={0.85}
        movement={0.8}
        angle={36}
      />

      {/* Navigation Bar */}
      <header className="sticky top-0 z-40 border-b border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-black/85 backdrop-blur-md">
        <div className="mx-auto w-[94%] max-w-[1440px] h-16 flex items-center justify-between gap-4">
          <button
            type="button"
            onClick={() => scrollToSection('home')}
            className="flex items-center gap-2.5 text-left hover:opacity-90 transition-opacity shrink-0 cursor-pointer"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#3B82F6] text-white shadow-xs">
              <Sprout className="h-5 w-5" />
            </div>
            <div className="leading-tight">
              <span className="block text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
                AI Interview Coach
              </span>
              <span className="hidden sm:block text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">
                Interview Training Studio
              </span>
            </div>
          </button>

          <nav
            aria-label="Primary"
            className="hidden md:flex items-center gap-7 text-sm font-medium text-[#475569] dark:text-[#A6B4C8]"
          >
            <button
              type="button"
              onClick={() => scrollToSection('home')}
              className="hover:text-[#2563EB] dark:hover:text-white transition-colors cursor-pointer"
            >
              Home
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('features')}
              className="hover:text-[#2563EB] dark:hover:text-white transition-colors cursor-pointer"
            >
              Features
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('how-it-works')}
              className="hover:text-[#2563EB] dark:hover:text-white transition-colors cursor-pointer"
            >
              How It Works
            </button>
            <button
              type="button"
              onClick={() => scrollToSection('about')}
              className="hover:text-[#2563EB] dark:hover:text-white transition-colors cursor-pointer"
            >
              About
            </button>
          </nav>

          <div className="hidden md:flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-2.5 py-2 text-xs font-semibold text-[#475569] dark:text-[#A6B4C8] hover:text-[#172033] dark:hover:text-white transition-colors cursor-pointer"
            >
              {isDark ? <Sun className="w-4 h-4 text-[#60A5FA]" /> : <Moon className="w-4 h-4 text-[#2563EB]" />}
              <span>{isDark ? 'Light' : 'Dark'}</span>
            </button>

            {token ? (
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#60A5FA] text-white px-4 py-2 text-sm font-semibold transition-colors"
              >
                <LayoutDashboard className="w-4 h-4" />
                <span>Open Dashboard</span>
              </Link>
            ) : (
              <>
                <Link
                  to="/login"
                  className="px-3.5 py-2 text-sm font-semibold text-[#475569] dark:text-[#A6B4C8] hover:text-[#172033] dark:hover:text-white transition-colors"
                >
                  Sign In
                </Link>
                <Link
                  to="/register"
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#3B82F6] hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#60A5FA] text-white px-4 py-2 text-sm font-semibold transition-colors"
                >
                  <span>Get Started</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </>
            )}
          </div>

          <div className="flex md:hidden items-center gap-2">
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
              className="rounded-lg p-2 text-[#475569] dark:text-[#A6B4C8] hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B]/75"
            >
              {isDark ? <Sun className="h-4 w-4 text-[#60A5FA]" /> : <Moon className="h-4 w-4 text-[#2563EB]" />}
            </button>
            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-label={mobileMenuOpen ? 'Close menu' : 'Open menu'}
              aria-expanded={mobileMenuOpen}
              className="rounded-lg p-2 text-[#172033] dark:text-[#E6F0FF] hover:bg-[#EEF3FA] dark:hover:bg-[#1C293B]/75 transition-colors cursor-pointer"
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile Navigation Drawer */}
        {mobileMenuOpen && (
          <div className="md:hidden border-t border-[#DCE3ED] dark:border-[#243247] bg-white/95 dark:bg-[#101722]/80 backdrop-blur-md px-4 py-4 space-y-3">
            <div className="flex flex-col space-y-1 text-sm font-medium text-[#475569] dark:text-[#A6B4C8]">
              <button
                type="button"
                onClick={() => scrollToSection('home')}
                className="text-left px-3 py-2 rounded-lg hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 hover:text-[#172033] dark:hover:text-white"
              >
                Home
              </button>
              <button
                type="button"
                onClick={() => scrollToSection('features')}
                className="text-left px-3 py-2 rounded-lg hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 hover:text-[#172033] dark:hover:text-white"
              >
                Features
              </button>
              <button
                type="button"
                onClick={() => scrollToSection('how-it-works')}
                className="text-left px-3 py-2 rounded-lg hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 hover:text-[#172033] dark:hover:text-white"
              >
                How It Works
              </button>
              <button
                type="button"
                onClick={() => scrollToSection('about')}
                className="text-left px-3 py-2 rounded-lg hover:bg-[#DCE8FA] dark:hover:bg-[#1C293B]/75 hover:text-[#172033] dark:hover:text-white"
              >
                About
              </button>
            </div>
            <div className="pt-3 border-t border-[#DCE3ED] dark:border-[#243247] flex flex-col gap-2">
              {token ? (
                <Link
                  to="/dashboard"
                  onClick={() => setMobileMenuOpen(false)}
                  className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#3B82F6] text-white px-4 py-2.5 text-sm font-semibold"
                >
                  <LayoutDashboard className="w-4 h-4" />
                  <span>Open Dashboard</span>
                </Link>
              ) : (
                <>
                  <Link
                    to="/login"
                    onClick={() => setMobileMenuOpen(false)}
                    className="inline-flex items-center justify-center rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-4 py-2.5 text-sm font-semibold text-[#172033] dark:text-[#E6F0FF]"
                  >
                    Sign In
                  </Link>
                  <Link
                    to="/register"
                    onClick={() => setMobileMenuOpen(false)}
                    className="inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#3B82F6] text-white px-4 py-2.5 text-sm font-semibold"
                  >
                    <span>Get Started</span>
                    <ArrowRight className="w-4 h-4" />
                  </Link>
                </>
              )}
            </div>
          </div>
        )}
      </header>

      <main className="relative z-10">
        {/* Hero Section */}
        <section
          id="home"
          className="mx-auto w-[94%] max-w-[1440px] pt-20 pb-24 sm:pt-28 sm:pb-32 text-center"
        >
          <div className="mx-auto max-w-3xl space-y-7">
            <h1 className="text-4xl sm:text-5xl lg:text-6xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF] leading-[1.1]">
              Turn Every Interview Into an <CanvasText text="Opportunity." />
            </h1>

            <p className="mx-auto max-w-2xl text-base sm:text-lg text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              Practice with an interactive AI interviewer, receive structured feedback, identify skill gaps, and build the confidence to perform better in real interviews.
            </p>

            <div className="flex flex-col sm:flex-row items-center justify-center gap-3.5 pt-2">
              <Link
                to={primaryDestination}
                className="w-full sm:w-auto inline-flex items-center justify-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#60A5FA] text-white px-6 py-3.5 text-sm font-semibold transition-colors shadow-xs"
              >
                <span>Start Practicing</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
              <button
                type="button"
                onClick={() => scrollToSection('features')}
                className="w-full sm:w-auto inline-flex items-center justify-center rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-[#101722]/80 backdrop-blur-md hover:bg-[#EEF3FA] dark:hover:bg-[#1C304E] text-[#172033] dark:text-[#E6F0FF] px-6 py-3.5 text-sm font-semibold transition-colors cursor-pointer"
              >
                Explore Features
              </button>
            </div>

            <div className="pt-4 flex flex-wrap items-center justify-center gap-x-6 gap-y-2.5 text-xs sm:text-sm">
              {HERO_INDICATORS.map((item) => (
                <div key={item} className="inline-flex items-center gap-2">
                  <CheckCircle2 className="h-4 w-4 text-[#22C55E] shrink-0" />
                  <span className="text-[#475569] dark:text-[#A6B4C8]">{item}</span>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Features Section */}
        <section
          id="features"
          className="scroll-mt-20 mx-auto w-[94%] max-w-[1440px] py-16 sm:py-20"
        >
          <div className="max-w-2xl mb-10">
            <span className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
              Core capabilities
            </span>
            <h2 className="mt-2 text-2xl sm:text-3xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
              Everything you need to prepare with structure
            </h2>
            <p className="mt-2 text-sm sm:text-base text-[#64748B] dark:text-[#8FA1BA]">
              Focused practice tools built to surface real gaps and turn every session into measurable progress.
            </p>
          </div>

          <div className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map((feature) => {
              return (
                <div
                  key={feature.title}
                  className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-sm p-6 hover:border-[#2563EB] dark:hover:border-[#3B82F6] transition-colors shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]"
                >
                  <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
                  <h3 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                    {feature.title}
                  </h3>
                  <p className="mt-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                    {feature.description}
                  </p>
                </div>
              );
            })}
          </div>
        </section>

        {/* How It Works Section */}
        <section
          id="how-it-works"
          className="scroll-mt-20 mx-auto w-[94%] max-w-[1440px] py-16 sm:py-20"
        >
          <div className="max-w-2xl mb-10">
            <span className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF]">
              How it works
            </span>
            <h2 className="mt-2 text-2xl sm:text-3xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
              Three steps from setup to sharper answers
            </h2>
          </div>

          <div className="grid gap-5 md:grid-cols-3">
            {HOW_IT_WORKS.map((item) => (
              <div
                key={item.step}
                className="relative rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-sm p-6 flex flex-col justify-between shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]"
              >
                <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
                <div>
                  <span className="inline-flex items-center rounded-md bg-[#DCE8FA] dark:bg-[#1746A2]/20 border border-[#DBEAFE] dark:border-[#243247] px-2.5 py-1 text-xs font-mono font-bold text-[#2563EB] dark:text-[#7DB2FF]">
                    Step {item.step}
                  </span>
                  <h3 className="mt-4 text-base font-bold text-[#172033] dark:text-[#E6F0FF] leading-snug">
                    {item.title}
                  </h3>
                  <p className="mt-2 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                    {item.description}
                  </p>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* About Section */}
        <section
          id="about"
          className="scroll-mt-20 mx-auto w-[94%] max-w-[1440px] py-12 sm:py-16"
        >
          <div className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-sm p-6 sm:p-8 lg:p-10 grid gap-8 lg:grid-cols-12 items-center shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
            <div className="lg:col-span-7 space-y-3">
              <span className="text-xs font-bold uppercase tracking-wider text-[#2563EB] dark:text-[#7DB2FF]">
                About the Coaching System
              </span>
              <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
                Transparent evaluation grounded in your actual answers
              </h2>
              <p className="text-sm sm:text-base text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
                Every response is reviewed against four clear rubric dimensions, Substance, Relevance, Supporting Detail, and Clarity, so you see exactly what worked, what was missing, and how to practice next.
              </p>
            </div>
            <div className="lg:col-span-5 grid grid-cols-2 gap-3 text-xs">
              {[
                { label: 'Substance', weight: '35% weight' },
                { label: 'Relevance', weight: '25% weight' },
                { label: 'Supporting Detail', weight: '25% weight' },
                { label: 'Clarity', weight: '15% weight' },
              ].map((dim) => (
                <div
                  key={dim.label}
                  className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#101722]/80 p-3.5"
                >
                  <div className="font-bold text-[#172033] dark:text-[#E6F0FF]">{dim.label}</div>
                  <div className="mt-0.5 text-[#2563EB] dark:text-[#7DB2FF] font-medium">
                    {dim.weight}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Final CTA Section */}
        <section className="mx-auto w-[94%] max-w-[1440px] py-16 sm:py-24">
          <div className="rounded-2xl border border-[#DCE3ED] dark:border-[#243247] bg-white/90 dark:bg-[#101722]/80 backdrop-blur-sm p-8 sm:p-12 text-center space-y-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
            <h2 className="text-2xl sm:text-4xl font-bold tracking-tight text-[#172033] dark:text-[#E6F0FF]">
              Your Next Interview Deserves Better Preparation.
            </h2>
            <p className="mx-auto max-w-xl text-sm sm:text-base text-[#475569] dark:text-[#A6B4C8]">
              Start practicing today and turn your weaknesses into strengths.
            </p>
            <div className="pt-2">
              <Link
                to={primaryDestination}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#1D4ED8] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#60A5FA] text-white px-7 py-3.5 text-sm font-semibold transition-colors"
              >
                <span>Get Started Free</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="relative z-10 border-t border-[#DCE3ED] dark:border-[#243247] bg-white/85 dark:bg-black/90 backdrop-blur-sm">
        <div className="mx-auto w-[94%] max-w-[1440px] py-10 flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
          <div className="space-y-1.5">
            <div className="flex items-center gap-2 text-[#172033] dark:text-[#E6F0FF] font-bold text-sm">
              <Sprout className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
              <span>AI Interview Coach</span>
            </div>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] max-w-md">
              Interactive AI mock interviews, structured rubric coaching, and targeted training plans.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-5 text-xs font-medium text-[#475569] dark:text-[#A6B4C8]">
            <button type="button" onClick={() => scrollToSection('home')} className="hover:text-[#2563EB] dark:hover:text-white cursor-pointer">
              Home
            </button>
            <button type="button" onClick={() => scrollToSection('features')} className="hover:text-[#2563EB] dark:hover:text-white cursor-pointer">
              Features
            </button>
            <button type="button" onClick={() => scrollToSection('how-it-works')} className="hover:text-[#2563EB] dark:hover:text-white cursor-pointer">
              How It Works
            </button>
            <button type="button" onClick={() => scrollToSection('about')} className="hover:text-[#2563EB] dark:hover:text-white cursor-pointer">
              About
            </button>
            <Link to="/privacy" className="hover:text-[#2563EB] dark:hover:text-white">
              Privacy Policy
            </Link>
            <Link to="/terms" className="hover:text-[#2563EB] dark:hover:text-white">
              Terms and Conditions
            </Link>
            <Link to="/login" className="hover:text-[#2563EB] dark:hover:text-white">
              Sign In
            </Link>
            <Link to="/register" className="text-[#2563EB] dark:text-[#7DB2FF] hover:underline">
              Get Started
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
