import React, { useState } from 'react';
import { isAxiosError } from 'axios';
import { useAuth } from '../context/AuthContext';
import api from '../lib/api';
import { Sprout, ArrowRight, Eye, EyeOff, RotateCcw } from 'lucide-react';
import { useNavigate, Link } from 'react-router-dom';
import { PredictiveArcBackground } from '../components/background/PredictiveArcBackground';
import { GlowingEffect } from '../components/ui/glowing-effect';

export default function Login() {
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState('');
  const [canRetry, setCanRetry] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const navigate = useNavigate();
  const { login } = useAuth();

  const submitLogin = async () => {
    setError('');
    setCanRetry(false);
    setIsLoading(true);

    const normalizedEmail = email.trim().toLowerCase();
    const params = new URLSearchParams();
    params.append('username', normalizedEmail);
    params.append('password', password);

    try {
      const res = await api.post('/auth/login', params, {
        headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
      });
      if (!res.data?.access_token) {
        setError('Authentication response was incomplete. Please try again.');
        setCanRetry(true);
        return;
      }
      login(res.data.access_token);
      navigate('/dashboard');
    } catch (err: unknown) {
      if (isAxiosError(err)) {
        if (!err.response) {
          setError('Cannot reach the authentication service. Check that the server is running and try again.');
          setCanRetry(true);
        } else if (err.response.status >= 500) {
          setError('The authentication service encountered a server error. Please try again shortly.');
          setCanRetry(true);
        } else if (err.response.status === 400 || err.response.status === 401) {
          const detail = typeof err.response.data?.detail === 'string' ? err.response.data.detail : '';
          if (detail.toLowerCase().includes('inactive')) {
            setError('Your account is currently inactive. Please contact support.');
          } else {
            setError('Invalid email or password. Please verify your credentials and try again.');
          }
        } else {
          setError('Unable to sign in right now. Please try again.');
        }
      } else {
        setError('Unable to sign in right now. Please try again.');
        setCanRetry(true);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitLogin();
  };

  return (
    <div className="relative min-h-screen flex items-center justify-center bg-[#080F1E] px-4 py-12 overflow-hidden">
      <PredictiveArcBackground forceDark canvasOpacity={1.0} offsetSidebar={false} />

      <main className="relative z-10 max-w-md w-full bg-[#EDF2F8]/95 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl shadow-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#DCE3ED] dark:border-[#243247] p-8">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div className="flex flex-col items-center text-center mb-7">
          <Link
            to="/"
            className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#3B82F6] text-[#93C5FD] mb-4 shadow-xs hover:opacity-90 transition-opacity"
            aria-label="Back to AI Interview Coach home"
          >
            <Sprout className="w-5 h-5" />
          </Link>
          <h1 className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">
            Sign in to AI Interview Coach
          </h1>
          <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] mt-1.5">
            Resume your structured interview practice and coaching reports
          </p>
        </div>

        {error && (
          <div role="alert" className="mb-5 p-3.5 bg-red-50 border border-red-200 text-red-700 rounded-lg text-sm space-y-2">
            <p>{error}</p>
            {canRetry && (
              <button
                type="button"
                onClick={() => void submitLogin()}
                className="inline-flex items-center gap-1.5 text-xs font-semibold text-red-800 hover:underline"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Retry Sign In</span>
              </button>
            )}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="login-email" className="block text-sm font-medium text-[#172033] dark:text-[#E2E8F0] mb-1.5">
              Email address
            </label>
            <input
              id="login-email"
              type="email"
              required
              autoComplete="email"
              placeholder="you@example.com"
              className="w-full px-3.5 py-2.5 bg-white dark:bg-[#172233]/65 border border-[#CBD5E1] dark:border-[#243247] rounded-lg text-sm text-[#172033] dark:text-[#E6F0FF] placeholder:text-[#94A3B8] dark:placeholder:text-[#8FA1BA] focus:outline-none focus:ring-2 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF] focus:border-[#2563EB]"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>

          <div>
            <label htmlFor="login-password" className="block text-sm font-medium text-[#172033] dark:text-[#E2E8F0] mb-1.5">
              Password
            </label>
            <div className="relative">
              <input
                id="login-password"
                type={showPassword ? 'text' : 'password'}
                required
                autoComplete="current-password"
                placeholder="Enter your password"
                className="w-full px-3.5 py-2.5 pr-10 bg-white dark:bg-[#172233]/65 border border-[#CBD5E1] dark:border-[#243247] rounded-lg text-sm text-[#172033] dark:text-[#E6F0FF] placeholder:text-[#94A3B8] dark:placeholder:text-[#8FA1BA] focus:outline-none focus:ring-2 focus:ring-[#2563EB] dark:focus:ring-[#7DB2FF] focus:border-[#2563EB]"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
              <button
                type="button"
                onClick={() => setShowPassword((prev) => !prev)}
                aria-label={showPassword ? 'Hide password' : 'Show password'}
                className="absolute inset-y-0 right-0 flex items-center px-3 text-[#64748B] hover:text-[#172033]"
              >
                {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
              </button>
            </div>
          </div>

          <button
            type="submit"
            disabled={isLoading}
            className="w-full inline-flex items-center justify-center gap-2 bg-[#3B82F6] hover:bg-[#3B82F6] disabled:opacity-50 text-white font-semibold py-2.5 px-4 rounded-lg transition-colors text-sm shadow-xs"
          >
            <span>{isLoading ? 'Signing in...' : 'Sign In'}</span>
            {!isLoading && <ArrowRight className="w-4 h-4" />}
          </button>
        </form>

        <div className="mt-6 pt-5 border-t border-[#DCE3ED] text-center text-sm text-[#64748B]">
          New to AI Interview Coach?{' '}
          <Link to="/register" className="text-[#2563EB] hover:text-[#1D4ED8] font-semibold">
            Create Account
          </Link>
        </div>
      </main>
    </div>
  );
}
