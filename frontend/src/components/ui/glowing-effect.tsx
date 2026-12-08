import React, { useEffect, useRef } from 'react';
import { cn } from '../../lib/cn';

export interface GlowingEffectProps {
  spread?: number;
  glow?: boolean;
  disabled?: boolean;
  proximity?: number;
  inactiveZone?: number;
  borderWidth?: number;
  className?: string;
}

export const GlowingEffect: React.FC<GlowingEffectProps> = ({
  spread = 40,
  glow = true,
  disabled = false,
  proximity = 64,
  inactiveZone = 0.01,
  borderWidth = 1.25,
  className,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (disabled || typeof window === 'undefined') return;
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return;
    if (window.matchMedia?.('(pointer: coarse)').matches) return;

    let rafId = 0;
    let lastX = 0;
    let lastY = 0;

    const updateGlow = () => {
      rafId = 0;
      const el = containerRef.current;
      if (!el) return;

      const rect = el.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;

      const centerX = rect.left + rect.width / 2;
      const centerY = rect.top + rect.height / 2;
      const distFromCenter = Math.hypot(lastX - centerX, lastY - centerY);
      const inactiveRadius = 0.5 * Math.min(rect.width, rect.height) * inactiveZone;

      if (distFromCenter < inactiveRadius) {
        el.style.setProperty('--active', '0');
        return;
      }

      const isActive =
        lastX > rect.left - proximity &&
        lastX < rect.right + proximity &&
        lastY > rect.top - proximity &&
        lastY < rect.bottom + proximity;

      el.style.setProperty('--active', isActive ? '1' : '0');
      if (!isActive) return;

      const angle =
        (Math.atan2(lastY - centerY, lastX - centerX) * 180) / Math.PI + 90;
      el.style.setProperty('--start', String(angle));
    };

    const handleMove = (e: PointerEvent) => {
      lastX = e.clientX;
      lastY = e.clientY;
      if (!rafId) {
        rafId = window.requestAnimationFrame(updateGlow);
      }
    };

    window.addEventListener('pointermove', handleMove, { passive: true });
    return () => {
      window.removeEventListener('pointermove', handleMove);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [disabled, inactiveZone, proximity]);

  if (disabled) return null;

  return (
    <div
      ref={containerRef}
      aria-hidden="true"
      className={cn(
        'pointer-events-none absolute inset-0 rounded-[inherit] transition-opacity duration-300',
        glow
          ? 'opacity-[max(0.08,var(--active,0))] dark:opacity-[max(0.12,var(--active,0))]'
          : 'opacity-[var(--active,0)]',
        className,
      )}
      style={
        {
          '--active': '0',
          '--start': '0',
          padding: `${borderWidth}px`,
          background: `conic-gradient(from calc(var(--start) * 1deg - ${spread}deg), rgba(125, 178, 255, 0.06) 0deg, rgba(125, 178, 255, 0.30) ${spread * 0.6}deg, rgba(125, 178, 255, 0.65) ${spread}deg, rgba(125, 178, 255, 0.25) ${spread * 1.4}deg, rgba(125, 178, 255, 0.06) ${spread * 2}deg)`,
          WebkitMask:
            'linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0)',
          WebkitMaskComposite: 'xor',
          maskComposite: 'exclude',
        } as React.CSSProperties
      }
    />
  );
};
