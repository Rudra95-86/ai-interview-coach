import React, { Component, type ErrorInfo, type ReactNode, useEffect, useState } from 'react';
import { PredictiveArcCanvas } from '@designcodeio/threeui';
import { useTheme } from '../../context/ThemeContext';
import './threeui-predictive-arc.css';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
}

class CanvasErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false };
  }

  static getDerivedStateFromError(): ErrorBoundaryState {
    return { hasError: true };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.warn('[PredictiveArcBackground] Graceful fallback:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return null;
    }
    return this.props.children;
  }
}

interface PredictiveArcBackgroundProps {
  /** Opacity of the animated canvas layer (0 to 1). Keeps cream theme readable. */
  canvasOpacity?: number;
  /** Offset left on desktop to sit behind main content beside the 64-unit sidebar. */
  offsetSidebar?: boolean;
  /** Render inside a relative parent container (e.g. Hero section) instead of fixed viewport. */
  contained?: boolean;
  /** Force Light Mode cream veil regardless of global theme. */
  forceLight?: boolean;
  /** Force Dark Mode veil regardless of global theme (e.g. auth pages). */
  forceDark?: boolean;
}

export const PredictiveArcBackground: React.FC<PredictiveArcBackgroundProps> = ({
  canvasOpacity,
  offsetSidebar = true,
  contained = false,
  forceLight = false,
  forceDark = false,
}) => {
  const { isDark: globalDark, reduceMotion: userReduceMotion } = useTheme();
  const isDark = forceLight ? false : forceDark ? true : globalDark;
  const effectiveOpacity = canvasOpacity ?? (isDark ? 1.0 : 0.52);
  const [osReducedMotion, setOsReducedMotion] = useState(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = (e: MediaQueryListEvent) => setOsReducedMotion(e.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  const reducedMotion = osReducedMotion || userReduceMotion;

  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none ${
        contained
          ? 'absolute inset-0'
          : `fixed inset-y-0 right-0 left-0 ${offsetSidebar ? 'md:left-64' : ''}`
      } z-0 overflow-hidden select-none print:hidden`}
    >
      {/* Layer 1: Exact ThreeUI PredictiveArcCanvas (signal-particles) */}
      <div
        className="shader-frame w-full h-full"
        style={{ opacity: effectiveOpacity }}
      >
        <CanvasErrorBoundary>
          <PredictiveArcCanvas
            variant="signal-particles"
            mode="dark"
            speed={reducedMotion ? 0 : 1.00}
            hue={215}
            saturation={0.95}
            brightness={1.00}
          />
        </CanvasErrorBoundary>
      </div>

      {/* Layer 2: Theme-aware translucent veil preserving readability & brand identity */}
      <div
        className={`absolute inset-0 transition-colors duration-300 ${
          isDark ? 'bg-[#080F1E]/35' : 'bg-[#F4F7FC]/68'
        }`}
      />
    </div>
  );
};

