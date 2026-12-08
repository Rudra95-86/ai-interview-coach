import React from 'react';
import { motion } from 'motion/react';
import { cn } from '../../lib/cn';

interface LoaderOneProps {
  label?: string;
  sublabel?: string;
  size?: 'sm' | 'md' | 'lg';
  className?: string;
}

const DOT_SIZES = {
  sm: 'h-2 w-2',
  md: 'h-3 w-3',
  lg: 'h-3.5 w-3.5',
};

const GAP_SIZES = {
  sm: 'gap-1.5',
  md: 'gap-2',
  lg: 'gap-2.5',
};

export const LoaderOne: React.FC<LoaderOneProps> = ({
  label,
  sublabel,
  size = 'md',
  className,
}) => {
  const transition = (delayIndex: number) => ({
    duration: 0.9,
    repeat: Infinity,
    repeatType: 'loop' as const,
    delay: delayIndex * 0.16,
    ease: [0.42, 0, 0.58, 1] as [number, number, number, number],
  });

  return (
    <div
      role="status"
      aria-live="polite"
      className={cn('flex flex-col items-center justify-center text-center', className)}
    >
      <div className={cn('flex items-center justify-center py-1', GAP_SIZES[size])}>
        {[0, 1, 2].map((i) => (
          <motion.span
            key={i}
            initial={{ y: 0, opacity: 0.55 }}
            animate={{ y: [0, -6, 0], opacity: [0.55, 1, 0.55] }}
            transition={transition(i)}
            className={cn(
              'rounded-full bg-gradient-to-b from-[#60A5FA] to-[#2563EB] shadow-xs ring-1 ring-[#2563EB]/25 dark:ring-[#60A5FA]/30',
              DOT_SIZES[size],
            )}
          />
        ))}
      </div>
      {label && (
        <p className="mt-3 text-sm font-semibold text-[#172B4D] dark:text-[#F1F5F9]">
          {label}
        </p>
      )}
      {sublabel && (
        <p className="mt-1 text-xs text-[#64748B] dark:text-[#8FA1BA] max-w-sm">
          {sublabel}
        </p>
      )}
    </div>
  );
};

