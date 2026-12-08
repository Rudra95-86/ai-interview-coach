import React, { useEffect, useRef, useState } from 'react';
import { cn } from '../../lib/cn';

interface CanvasTextProps {
  text: string;
  className?: string;
  colors?: string[];
  darkColors?: string[];
  animationDuration?: number;
  lineWidth?: number;
}

const DEFAULT_LIGHT_COLORS = [
  'rgba(29, 78, 216, 0.95)',
  'rgba(37, 99, 235, 0.92)',
  'rgba(59, 130, 246, 0.90)',
  'rgba(30, 64, 175, 0.95)',
];

const DEFAULT_DARK_COLORS = [
  'rgba(96, 165, 250, 0.98)',
  'rgba(59, 130, 246, 0.95)',
  'rgba(147, 197, 253, 0.95)',
  'rgba(37, 99, 235, 0.92)',
];

export const CanvasText: React.FC<CanvasTextProps> = ({
  text,
  className,
  colors = DEFAULT_LIGHT_COLORS,
  darkColors = DEFAULT_DARK_COLORS,
  animationDuration = 5,
  lineWidth = 1.4,
}) => {
  const spanRef = useRef<HTMLSpanElement>(null);
  const [bgImage, setBgImage] = useState<string>('');
  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
  });

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return;
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const update = () => setReducedMotion(mq.matches);
    update();
    mq.addEventListener?.('change', update);
    return () => mq.removeEventListener?.('change', update);
  }, []);

  useEffect(() => {
    if (reducedMotion || typeof document === 'undefined') return;

    const canvas = document.createElement('canvas');
    canvas.width = 220;
    canvas.height = 56;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    let lastDraw = 0;
    let isVisible = true;
    const startTime = performance.now();

    const observer =
      typeof IntersectionObserver !== 'undefined' && spanRef.current
        ? new IntersectionObserver(
            (entries) => {
              isVisible = entries[0]?.isIntersecting ?? true;
            },
            { threshold: 0.05 },
          )
        : null;

    if (observer && spanRef.current) {
      observer.observe(spanRef.current);
    }

    const drawFrame = (now: number) => {
      rafId = window.requestAnimationFrame(drawFrame);
      if (!isVisible || document.hidden || now - lastDraw < 42) return;
      lastDraw = now;

      const isDark = document.documentElement.classList.contains('dark');
      const palette = isDark ? darkColors : colors;
      const elapsed = ((now - startTime) / 1000) / Math.max(animationDuration, 1);

      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Base Electric Blue gradient
      const baseGrad = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
      baseGrad.addColorStop(0, palette[0]);
      baseGrad.addColorStop(0.5, palette[1] || palette[0]);
      baseGrad.addColorStop(1, palette[2] || palette[0]);
      ctx.fillStyle = baseGrad;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Animated subtle light wave lines across the text surface
      ctx.lineWidth = lineWidth;
      for (let i = 0; i < 6; i++) {
        ctx.beginPath();
        ctx.strokeStyle = palette[i % palette.length];
        ctx.globalAlpha = isDark ? 0.55 : 0.45;
        const yBase = (canvas.height / 6) * i + 4;
        for (let x = 0; x <= canvas.width; x += 12) {
          const phase = elapsed * Math.PI * 2 + x * 0.045 + i * 0.85;
          const y = yBase + Math.sin(phase) * 7;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;

      try {
        setBgImage(`url(${canvas.toDataURL('image/png')})`);
      } catch {
        // Fallback to static color
      }
    };

    rafId = window.requestAnimationFrame(drawFrame);
    return () => {
      window.cancelAnimationFrame(rafId);
      observer?.disconnect();
    };
  }, [animationDuration, colors, darkColors, lineWidth, reducedMotion]);

  if (reducedMotion || !bgImage) {
    return (
      <span
        ref={spanRef}
        className={cn('text-[#2563EB] dark:text-[#60A5FA]', className)}
      >
        {text}
      </span>
    );
  }

  return (
    <span
      ref={spanRef}
      className={cn(
        'inline-block bg-clip-text text-transparent [-webkit-background-clip:text]',
        className,
      )}
      style={{
        backgroundImage: bgImage,
        backgroundSize: '100% 100%',
      }}
    >
      {text}
    </span>
  );
};

