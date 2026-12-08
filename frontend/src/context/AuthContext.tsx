import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import api from '../lib/api';

export interface NotificationPreferences {
  in_app_interview_reminders?: boolean;
  in_app_training_reminders?: boolean;
  in_app_weekly_summaries?: boolean;
  in_app_product_updates?: boolean;
  email_notifications?: boolean;
}

export interface SchedulingAvailabilityPreferences {
  preferred_days?: string[];
  time_windows?: string[];
  preferred_duration_minutes?: number;
  timezone?: string;
  reminder_24h?: boolean;
  reminder_1h?: boolean;
  email_reminders?: boolean;
}

export interface UserPreferences {
  preferred_role?: string | null;
  experience_level?: string | null;
  default_category?: 'Behavioral' | 'Technical' | 'Mixed' | null;
  default_difficulty?: string | null;
  preferred_mode?: 'ai_interviewer' | 'self_paced' | null;
  preferred_personality?: 'professional' | 'friendly' | 'challenging' | 'technical' | null;
  speech_language?: string | null;
  preferred_mic_id?: string | null;
  preferred_camera_id?: string | null;
  reduce_motion?: boolean;
  high_contrast?: boolean;
  font_size?: 'small' | 'medium' | 'large';
  notifications?: NotificationPreferences;
  availability?: SchedulingAvailabilityPreferences;
}

export interface User {
  id: number;
  email: string;
  full_name?: string | null;
  is_admin: boolean;
  created_at?: string;
  preferences?: UserPreferences | null;
}

interface AuthContextType {
  user: User | null;
  token: string | null;
  login: (token: string) => void;
  logout: () => void;
  refreshUser: () => Promise<void>;
  updateUserState: (updated: User) => void;
  isLoading: boolean;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

const USER_SCOPED_STORAGE_KEYS = [
  'access_token',
  'targetRole',
  'experienceLevel',
  'defaultCategory',
  'defaultDifficulty',
  'interviewerMode',
  'interviewerPersonality',
  'speechLanguage',
  'preferredMicId',
  'preferredCameraId',
  'jobDescription',
  'resumeText',
];

function syncPreferencesToLocalStorage(prefs?: UserPreferences | null) {
  if (!prefs || typeof window === 'undefined') return;
  try {
    if (prefs.preferred_role) window.localStorage.setItem('targetRole', prefs.preferred_role);
    if (prefs.experience_level) window.localStorage.setItem('experienceLevel', prefs.experience_level);
    if (prefs.default_category) window.localStorage.setItem('defaultCategory', prefs.default_category);
    if (prefs.default_difficulty) window.localStorage.setItem('defaultDifficulty', prefs.default_difficulty);
    if (prefs.preferred_mode) window.localStorage.setItem('interviewerMode', prefs.preferred_mode);
    if (prefs.preferred_personality) window.localStorage.setItem('interviewerPersonality', prefs.preferred_personality);
    if (prefs.speech_language) window.localStorage.setItem('speechLanguage', prefs.speech_language);
    if (prefs.preferred_mic_id) window.localStorage.setItem('preferredMicId', prefs.preferred_mic_id);
    if (prefs.preferred_camera_id) window.localStorage.setItem('preferredCameraId', prefs.preferred_camera_id);
  } catch {
    // Ignore storage errors
  }
}

export const AuthProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(localStorage.getItem('access_token'));
  const [isLoading, setIsLoading] = useState(true);

  const logout = useCallback(() => {
    for (const key of USER_SCOPED_STORAGE_KEYS) {
      localStorage.removeItem(key);
    }
    try {
      sessionStorage.removeItem('dashboard_intro_seen');
      sessionStorage.removeItem('dashboard_intro_pending');
    } catch {
      // Ignore storage errors
    }
    setToken(null);
    setUser(null);
  }, []);

  const refreshUser = useCallback(async () => {
    if (!token) return;
    try {
      const response = await api.get('/auth/me');
      setUser(response.data);
      syncPreferencesToLocalStorage(response.data?.preferences);
    } catch {
      console.error('Token invalid or expired');
      logout();
    }
  }, [token, logout]);

  const updateUserState = useCallback((updated: User) => {
    setUser(updated);
    syncPreferencesToLocalStorage(updated.preferences);
  }, []);

  useEffect(() => {
    const fetchUser = async () => {
      if (token) {
        await refreshUser();
      }
      setIsLoading(false);
    };
    void fetchUser();
  }, [token, refreshUser]);

  const login = (newToken: string) => {
    localStorage.setItem('access_token', newToken);
    try {
      sessionStorage.removeItem('dashboard_intro_seen');
      sessionStorage.setItem('dashboard_intro_pending', '1');
    } catch {
      // Ignore storage errors
    }
    setToken(newToken);
  };

  return (
    <AuthContext.Provider value={{ user, token, login, logout, refreshUser, updateUserState, isLoading }}>
      {children}
    </AuthContext.Provider>
  );
};

// eslint-disable-next-line react-refresh/only-export-components
export const useAuth = () => {
  const context = useContext(AuthContext);
  if (context === undefined) throw new Error('useAuth must be used within an AuthProvider');
  return context;
};
