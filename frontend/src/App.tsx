import React, { Suspense, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { MotionConfig } from 'motion/react';
import { AuthProvider, useAuth } from './context/AuthContext';
import { ThemeProvider } from './context/ThemeContext';
import DashboardLayout from './components/layout/DashboardLayout';
import LoadingSpinner from './components/common/LoadingSpinner';

import Login from './pages/Login';
import Register from './pages/Register';

const Landing = lazy(() => import('./pages/Landing'));
const PrivacyPolicy = lazy(() => import('./pages/PrivacyPolicy'));
const Terms = lazy(() => import('./pages/Terms'));
const Dashboard = lazy(() => import('./pages/Dashboard'));
const Resume = lazy(() => import('./pages/Resume'));
const JobDescription = lazy(() => import('./pages/JobDescription'));
const Interview = lazy(() => import('./pages/Interview'));
const Results = lazy(() => import('./pages/Results'));
const Practice = lazy(() => import('./pages/Practice'));
const WeaknessMap = lazy(() => import('./pages/WeaknessMap'));
const History = lazy(() => import('./pages/History'));
const TrainingSchedule = lazy(() => import('./pages/TrainingSchedule'));
const Settings = lazy(() => import('./pages/Settings'));
const AdminGovernance = lazy(() => import('./pages/AdminGovernance'));

const ProtectedRoute = ({ children }: { children: React.ReactNode }) => {
  const { token, isLoading } = useAuth();

  if (isLoading) {
    return (
      <div className="flex items-center justify-center min-h-screen bg-[#EDF2F8]">
        <LoadingSpinner />
      </div>
    );
  }

  if (!token) {
    return <Navigate to="/login" />;
  }

  return <>{children}</>;
};

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <ThemeProvider>
        <AuthProvider>
        <BrowserRouter>
          <Suspense
            fallback={
              <div className="flex items-center justify-center min-h-screen bg-[#EDF2F8] dark:bg-[#05070C]">
                <LoadingSpinner />
              </div>
            }
          >
            <Routes>
              <Route path="/" element={<Landing />} />
              <Route path="/privacy" element={<PrivacyPolicy />} />
              <Route path="/terms" element={<Terms />} />
              <Route path="/login" element={<Login />} />
              <Route path="/register" element={<Register />} />
              <Route path="/weakness-map" element={<Navigate to="/weakness" replace />} />

              <Route
                element={
                  <ProtectedRoute>
                    <DashboardLayout />
                  </ProtectedRoute>
                }
              >
                <Route path="/dashboard" element={<Dashboard />} />
                <Route path="/resume" element={<Resume />} />
                <Route path="/job" element={<JobDescription />} />
                <Route path="/practice" element={<Practice />} />
                <Route path="/weakness" element={<WeaknessMap />} />
                <Route path="/history" element={<History />} />
                <Route path="/schedule" element={<TrainingSchedule />} />
                <Route path="/settings" element={<Settings />} />
                <Route path="/governance" element={<AdminGovernance />} />
                <Route path="/results/:id" element={<Results />} />
              </Route>

              <Route
                path="/interview"
                element={
                  <ProtectedRoute>
                    <Interview />
                  </ProtectedRoute>
                }
              />
            </Routes>
          </Suspense>
        </BrowserRouter>
      </AuthProvider>
    </ThemeProvider>
    </MotionConfig>
  );
}
