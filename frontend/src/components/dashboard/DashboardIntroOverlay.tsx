import { useEffect, useId, useLayoutEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { Sprout } from 'lucide-react';
import { motion } from 'motion/react';

const INTRO_SEEN_KEY = 'dashboard_intro_seen';
const INTRO_PENDING_KEY = 'dashboard_intro_pending';
const SMOOTH_EASE: [number, number, number, number] = [0.22, 1, 0.36, 1];

interface TargetMetrics {
  dx: number;
  dy: number;
  targetScale: number;
  originX: number;
  originY: number;
  maxRadius: number;
}

function measureTargetLogo(): TargetMetrics {
  const vw = typeof window !== 'undefined' ? window.innerWidth : 1440;
  const vh = typeof window !== 'undefined' ? window.innerHeight : 960;
  const centerX = vw / 2;
  const centerY = vh / 2;

  const candidates = Array.from(
    document.querySelectorAll<HTMLElement>('a[href="/dashboard"] > div')
  );
  const visibleLogo = candidates.find((el) => {
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  });

  let originX = vw < 768 ? 34 : 38;
  let originY = vw < 768 ? 28 : 38;
  let targetScale = 36 / 64;

  if (visibleLogo) {
    const rect = visibleLogo.getBoundingClientRect();
    originX = rect.left + rect.width / 2;
    originY = rect.top + rect.height / 2;
    targetScale = rect.width / 64;
  }

  const maxRadius =
    Math.hypot(Math.max(originX, vw - originX), Math.max(originY, vh - originY)) + 48;

  return {
    dx: originX - centerX,
    dy: originY - centerY,
    targetScale,
    originX,
    originY,
    maxRadius,
  };
}

function shouldPlayIntro(): boolean {
  if (typeof window === 'undefined') return false;
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    try {
      window.sessionStorage.removeItem(INTRO_PENDING_KEY);
    } catch {
      // Ignore storage errors
    }
    return false;
  }
  try {
    if (window.sessionStorage.getItem(INTRO_PENDING_KEY) === '1') {
      return true;
    }
    return window.sessionStorage.getItem(INTRO_SEEN_KEY) !== '1';
  } catch {
    return true;
  }
}

export default function DashboardIntroOverlay() {
  const [visible, setVisible] = useState<boolean>(() => shouldPlayIntro());
  const [stage, setStage] = useState<'center' | 'dock' | 'reveal'>('center');
  const [metrics, setMetrics] = useState<TargetMetrics>(() => ({
    dx: -682,
    dy: -442,
    targetScale: 36 / 64,
    originX: 38,
    originY: 38,
    maxRadius: 1800,
  }));
  const maskId = useId();

  useLayoutEffect(() => {
    if (!visible) return;
    setMetrics(measureTargetLogo());
  }, [visible]);

  useEffect(() => {
    if (!visible) return;

    const dockTimer = window.setTimeout(() => {
      setMetrics(measureTargetLogo());
      setStage('dock');
    }, 1350);

    const revealTimer = window.setTimeout(() => {
      setStage('reveal');
    }, 1900);

    const doneTimer = window.setTimeout(() => {
      try {
        window.sessionStorage.setItem(INTRO_SEEN_KEY, '1');
        window.sessionStorage.removeItem(INTRO_PENDING_KEY);
      } catch {
        // Ignore storage errors in restricted environments
      }
      setVisible(false);
    }, 2950);

    return () => {
      window.clearTimeout(dockTimer);
      window.clearTimeout(revealTimer);
      window.clearTimeout(doneTimer);
    };
  }, [visible]);

  if (!visible) return null;

  const isDocking = stage === 'dock' || stage === 'reveal';
  const isRevealing = stage === 'reveal';

  if (typeof document === 'undefined') return null;

  return createPortal(
    <div
      aria-hidden="true"
      data-testid="dashboard-intro-overlay"
      className={`fixed inset-0 z-[100] overflow-hidden ${
        isRevealing ? 'pointer-events-none' : 'pointer-events-auto'
      }`}
    >
      {/* Midnight Navy overlay with expanding upper-left circular reveal mask */}
      <svg
        className="absolute inset-0 h-full w-full pointer-events-none"
        preserveAspectRatio="none"
      >
        <defs>
          <mask id={maskId}>
            <rect width="100%" height="100%" fill="white" />
            <motion.circle
              cx={metrics.originX}
              cy={metrics.originY}
              initial={{ r: 0 }}
              animate={{ r: isRevealing ? metrics.maxRadius : 0 }}
              transition={{ duration: 1.0, ease: SMOOTH_EASE }}
              fill="black"
            />
          </mask>
        </defs>
        <rect
          width="100%"
          height="100%"
          fill="#080F1E"
          mask={`url(#${maskId})`}
        />
      </svg>

      {/* Subtle centered radial glow */}
      <motion.div
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{
          opacity: isDocking ? 0 : 1,
          scale: isDocking ? 0.95 : 1,
        }}
        transition={{ duration: 0.6, ease: SMOOTH_EASE }}
        className="pointer-events-none absolute inset-0 flex items-center justify-center"
      >
        <div
          className="h-[340px] w-[340px] sm:h-[420px] sm:w-[420px] rounded-full"
          style={{
            background:
              'radial-gradient(circle, rgba(37, 99, 235, 0.22) 0%, rgba(37, 99, 235, 0.06) 45%, transparent 72%)',
          }}
        />
      </motion.div>

      {/* Centered Logo that docks smoothly to the dashboard sidebar/header logo */}
      <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
        <motion.div
          initial={{ opacity: 0, scale: 0.84, x: 0, y: 0 }}
          animate={
            isRevealing
              ? {
                  opacity: 0,
                  scale: metrics.targetScale,
                  x: metrics.dx,
                  y: metrics.dy,
                }
              : isDocking
              ? {
                  opacity: 1,
                  scale: metrics.targetScale,
                  x: metrics.dx,
                  y: metrics.dy,
                }
              : {
                  opacity: 1,
                  scale: 1,
                  x: 0,
                  y: 0,
                }
          }
          transition={{
            opacity: { duration: isRevealing ? 0.24 : 0.55, ease: SMOOTH_EASE },
            scale: { duration: isDocking ? 0.72 : 0.65, ease: SMOOTH_EASE },
            x: { duration: 0.72, ease: SMOOTH_EASE },
            y: { duration: 0.72, ease: SMOOTH_EASE },
          }}
          className="flex h-16 w-16 items-center justify-center rounded-2xl bg-[#2563EB] text-white"
          style={{
            boxShadow: isDocking
              ? '0 4px 16px rgba(37, 99, 235, 0.25)'
              : '0 0 38px rgba(37, 99, 235, 0.36)',
          }}
        >
          <Sprout className="h-9 w-9" />
        </motion.div>
      </div>

      {/* Brand Name & Subtle Subtitle */}
      <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
        <motion.div
          initial={{ opacity: 0, y: 12 }}
          animate={
            isDocking
              ? { opacity: 0, y: -6 }
              : { opacity: 1, y: 0 }
          }
          transition={{
            duration: isDocking ? 0.32 : 0.6,
            delay: isDocking ? 0 : 0.22,
            ease: SMOOTH_EASE,
          }}
          className="mt-32 text-center px-6"
        >
          <div className="text-xl sm:text-2xl font-bold tracking-tight text-[#F1F5F9]">
            AI Interview Coach
          </div>
          <div className="mt-1.5 text-[10px] sm:text-[11px] font-semibold uppercase tracking-[0.22em] text-[#8FA1BA]">
            INTERVIEW PREPARATION PLATFORM
          </div>
        </motion.div>
      </div>
    </div>,
    document.body
  );
}

