import React, { useEffect, useRef } from 'react';

export interface SparklesProps {
  background?: string;
  color?: string;
  density?: number;
  size?: number;
  speed?: number;
  particleSpeed?: number;
  movement?: number;
  angle?: number;
  className?: string;
}

interface Particle {
  x: number;
  y: number;
  r: number;
  baseAlpha: number;
  phase: number;
  twinkleRate: number;
  speedFactor: number;
  swayOffset: number;
}

export const Sparkles: React.FC<SparklesProps> = ({
  background = '#050807',
  color = '#FFFFFF',
  density = 1.5,
  size = 1.25,
  speed = 2,
  particleSpeed = 1,
  movement = 1,
  angle = 36,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const motionQuery =
      typeof window !== 'undefined' && window.matchMedia
        ? window.matchMedia('(prefers-reduced-motion: reduce)')
        : null;
    let prefersReducedMotion = Boolean(motionQuery?.matches);

    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || 1, 2);
    let particles: Particle[] = [];
    let rafId = 0;
    let lastTime = performance.now();

    const rad = (angle * Math.PI) / 180;
    const dirX = Math.cos(rad);
    const dirY = -Math.sin(rad);

    const buildParticles = () => {
      // Scale density (1-2) to viewport area cleanly, capped for low CPU usage
      const areaCount = Math.round(((width * height) / 14000) * Math.max(0.5, density));
      const count = Math.min(180, Math.max(45, areaCount));
      particles = Array.from({ length: count }, () => ({
        x: Math.random() * width,
        y: Math.random() * height,
        r: Math.max(0.6, size * (0.65 + Math.random() * 0.7)),
        baseAlpha: 0.25 + Math.random() * 0.65,
        phase: Math.random() * Math.PI * 2,
        twinkleRate: 0.7 + Math.random() * 1.1,
        speedFactor: 0.55 + Math.random() * 0.9,
        swayOffset: Math.random() * Math.PI * 2,
      }));
    };

    const handleResize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      buildParticles();
    };

    const drawFrame = (now: number) => {
      const dt = Math.min(0.05, (now - lastTime) / 1000);
      lastTime = now;
      const t = now / 1000;

      ctx.clearRect(0, 0, width, height);

      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];

        if (!prefersReducedMotion) {
          const velocity = 14 * particleSpeed * p.speedFactor * dt;
          p.x += dirX * velocity + Math.cos(t * 0.8 + p.swayOffset) * movement * 4 * dt;
          p.y += dirY * velocity + Math.sin(t * 0.6 + p.swayOffset) * movement * 3 * dt;

          if (p.x > width + 8) p.x = -8;
          else if (p.x < -8) p.x = width + 8;
          if (p.y > height + 8) p.y = -8;
          else if (p.y < -8) p.y = height + 8;
        }

        const flicker = prefersReducedMotion
          ? 0.75
          : 0.45 + 0.55 * Math.sin(t * speed * p.twinkleRate + p.phase);

        ctx.globalAlpha = Math.max(0.08, Math.min(1, p.baseAlpha * flicker));
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.globalAlpha = 1;

      if (!prefersReducedMotion) {
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    handleResize();
    if (prefersReducedMotion) {
      drawFrame(performance.now());
    } else {
      rafId = window.requestAnimationFrame(drawFrame);
    }

    const handleMotionChange = (e: MediaQueryListEvent) => {
      prefersReducedMotion = e.matches;
      if (prefersReducedMotion) {
        if (rafId) {
          window.cancelAnimationFrame(rafId);
          rafId = 0;
        }
        drawFrame(performance.now());
      } else if (!rafId) {
        lastTime = performance.now();
        rafId = window.requestAnimationFrame(drawFrame);
      }
    };

    motionQuery?.addEventListener('change', handleMotionChange);
    window.addEventListener('resize', handleResize);
    return () => {
      motionQuery?.removeEventListener('change', handleMotionChange);
      window.removeEventListener('resize', handleResize);
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [angle, color, density, movement, particleSpeed, size, speed]);

  return (
    <div
      aria-hidden="true"
      className={`fixed inset-0 z-0 pointer-events-none overflow-hidden ${className}`}
      style={{ backgroundColor: background }}
    >
      <canvas ref={canvasRef} className="block w-full h-full pointer-events-none" />
    </div>
  );
};

