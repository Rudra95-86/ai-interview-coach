import React, { createContext, useContext, useEffect, useState, useCallback } from 'react';

export type ThemeMode = 'light' | 'dark';
export type FontSizePreference = 'small' | 'medium' | 'large';

const STORAGE_KEY = 'theme';
const REDUCE_MOTION_KEY = 'a11y_reduce_motion';
const HIGH_CONTRAST_KEY = 'a11y_high_contrast';
const FONT_SIZE_KEY = 'a11y_font_size';

function readStoredTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === 'dark' || saved === 'light') {
      return saved;
    }
  } catch {
    // Fallback safely if localStorage is blocked
  }
  return 'dark';
}

function readStoredBool(key: string): boolean {
  try {
    return window.localStorage.getItem(key) === 'true';
  } catch {
    return false;
  }
}

function readStoredFontSize(): FontSizePreference {
  try {
    const saved = window.localStorage.getItem(FONT_SIZE_KEY);
    if (saved === 'small' || saved === 'medium' || saved === 'large') {
      return saved;
    }
  } catch {
    // Ignore
  }
  return 'medium';
}

function applyThemeToDocument(theme: ThemeMode) {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  root.classList.toggle('dark', theme === 'dark');
  root.dataset.theme = theme;
}

function applyAccessibilityToDocument(
  reduceMotion: boolean,
  highContrast: boolean,
  fontSize: FontSizePreference
) {
  if (typeof document === 'undefined') return;
  const root = document.documentElement;
  root.classList.toggle('reduce-motion', reduceMotion);
  root.classList.toggle('high-contrast', highContrast);
  root.dataset.fontSize = fontSize;
  root.style.fontSize =
    fontSize === 'small' ? '14px' : fontSize === 'large' ? '18px' : '16px';
}

interface ThemeContextValue {
  theme: ThemeMode;
  isDark: boolean;
  setTheme: (next: ThemeMode) => void;
  toggleTheme: () => void;
  reduceMotion: boolean;
  setReduceMotion: (next: boolean) => void;
  highContrast: boolean;
  setHighContrast: (next: boolean) => void;
  fontSize: FontSizePreference;
  setFontSize: (next: FontSizePreference) => void;
}

const ThemeContext = createContext<ThemeContextValue | undefined>(undefined);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeMode>(() => {
    const initial = readStoredTheme();
    applyThemeToDocument(initial);
    return initial;
  });

  const [reduceMotion, setReduceMotionState] = useState<boolean>(() =>
    readStoredBool(REDUCE_MOTION_KEY)
  );
  const [highContrast, setHighContrastState] = useState<boolean>(() =>
    readStoredBool(HIGH_CONTRAST_KEY)
  );
  const [fontSize, setFontSizeState] = useState<FontSizePreference>(() =>
    readStoredFontSize()
  );

  useEffect(() => {
    applyThemeToDocument(theme);
    try {
      window.localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // Ignore storage write errors (private browsing / quota)
    }
  }, [theme]);

  useEffect(() => {
    applyAccessibilityToDocument(reduceMotion, highContrast, fontSize);
    try {
      window.localStorage.setItem(REDUCE_MOTION_KEY, String(reduceMotion));
      window.localStorage.setItem(HIGH_CONTRAST_KEY, String(highContrast));
      window.localStorage.setItem(FONT_SIZE_KEY, fontSize);
    } catch {
      // Ignore storage write errors
    }
  }, [reduceMotion, highContrast, fontSize]);

  const setTheme = useCallback((next: ThemeMode) => {
    setThemeState(next);
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeState((prev) => (prev === 'dark' ? 'light' : 'dark'));
  }, []);

  const setReduceMotion = useCallback((next: boolean) => {
    setReduceMotionState(next);
  }, []);

  const setHighContrast = useCallback((next: boolean) => {
    setHighContrastState(next);
  }, []);

  const setFontSize = useCallback((next: FontSizePreference) => {
    setFontSizeState(next);
  }, []);

  return (
    <ThemeContext.Provider
      value={{
        theme,
        isDark: theme === 'dark',
        setTheme,
        toggleTheme,
        reduceMotion,
        setReduceMotion,
        highContrast,
        setHighContrast,
        fontSize,
        setFontSize,
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used within a ThemeProvider');
  return ctx;
}
