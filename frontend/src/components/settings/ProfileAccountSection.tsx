import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { CheckCircle2, AlertCircle, Eye, EyeOff, Loader2 } from 'lucide-react';
import api from '../../lib/api';
import { useAuth } from '../../context/AuthContext';
import { GlowingEffect } from '../ui/glowing-effect';

function getInitials(fullName?: string | null, email?: string): string {
  if (fullName && fullName.trim()) {
    const parts = fullName.trim().split(/\s+/);
    return (parts[0][0] + (parts[1]?.[0] || '')).toUpperCase();
  }
  if (email) return email.slice(0, 2).toUpperCase();
  return 'IC';
}

export default function ProfileAccountSection() {
  const { user, updateUserState, logout } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState(user?.full_name || '');
  const [profileSaving, setProfileSaving] = useState(false);
  const [profileStatus, setProfileStatus] = useState<{ type: 'success' | 'error'; msg: string } | null>(null);

  const [currentPassword, setCurrentPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPasswords, setShowPasswords] = useState(false);
  const [passwordSaving, setPasswordSaving] = useState(false);
  const [passwordStatus, setPasswordStatus] = useState<{ type: 'success' | 'error'; msg: string } | null>(null);

  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [deletePassword, setDeletePassword] = useState('');
  const [deleteConfirmText, setDeleteConfirmText] = useState('');
  const [deleteError, setDeleteError] = useState('');
  const [deletingAccount, setDeletingAccount] = useState(false);

  useEffect(() => {
    setFullName(user?.full_name || '');
  }, [user?.full_name]);

  const handleSaveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = fullName.trim();
    if (!trimmed) {
      setProfileStatus({ type: 'error', msg: 'Please enter your full name.' });
      return;
    }
    setProfileSaving(true);
    setProfileStatus(null);
    try {
      const res = await api.patch('/auth/profile', { full_name: trimmed });
      updateUserState(res.data);
      setProfileStatus({ type: 'success', msg: 'Profile updated.' });
    } catch (err: any) {
      setProfileStatus({
        type: 'error',
        msg: err.response?.data?.detail || 'Could not update profile.',
      });
    } finally {
      setProfileSaving(false);
    }
  };

  const handleChangePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setPasswordStatus(null);
    if (newPassword.length < 8) {
      setPasswordStatus({ type: 'error', msg: 'New password must be at least 8 characters.' });
      return;
    }
    if (newPassword !== confirmPassword) {
      setPasswordStatus({ type: 'error', msg: 'New passwords do not match.' });
      return;
    }
    setPasswordSaving(true);
    try {
      await api.post('/auth/change-password', {
        current_password: currentPassword,
        new_password: newPassword,
      });
      setCurrentPassword('');
      setNewPassword('');
      setConfirmPassword('');
      setPasswordStatus({ type: 'success', msg: 'Password updated successfully.' });
    } catch (err: any) {
      setPasswordStatus({
        type: 'error',
        msg: err.response?.data?.detail || 'Failed to update password.',
      });
    } finally {
      setPasswordSaving(false);
    }
  };

  const handleDeleteAccount = async (e: React.FormEvent) => {
    e.preventDefault();
    setDeleteError('');
    if (deleteConfirmText.trim().toUpperCase() !== 'DELETE') {
      setDeleteError('Type DELETE to confirm permanent account removal.');
      return;
    }
    if (!deletePassword) {
      setDeleteError('Enter your current password to confirm.');
      return;
    }
    setDeletingAccount(true);
    try {
      await api.delete('/auth/account', { data: { password: deletePassword } });
      logout();
      navigate('/');
    } catch (err: any) {
      setDeleteError(err.response?.data?.detail || 'Could not delete account.');
      setDeletingAccount(false);
    }
  };

  const createdDate = user?.created_at
    ? new Date(user.created_at).toLocaleDateString(undefined, { year: 'numeric', month: 'short', day: 'numeric' })
    : 'Not available';

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Profile Details Card */}
        <form
          onSubmit={handleSaveProfile}
          className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-5"
        >
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center gap-4">
            <div className="w-14 h-14 rounded-2xl bg-[#3B82F6] text-white flex items-center justify-center text-lg font-bold tracking-tight shrink-0 shadow-xs">
              {getInitials(user?.full_name, user?.email)}
            </div>
            <div className="min-w-0">
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Profile &amp; Account Details
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5 truncate">
                {user?.email || 'Authenticated account'}
              </p>
            </div>
          </div>

          <div>
            <label htmlFor="settings-full-name" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1.5">
              Full Name
            </label>
            <input
              id="settings-full-name"
              type="text"
              maxLength={150}
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Enter your full name"
              className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3.5 py-2.5 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
            />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3">
              <span className="text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">Email Address</span>
              <p className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] mt-1 truncate" title={user?.email}>
                {user?.email || 'Not available'}
              </p>
            </div>
            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3">
              <span className="text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">Account Role</span>
              <p className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] mt-1">
                {user?.is_admin ? 'Administrator' : 'Candidate'}
              </p>
            </div>
            <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-3">
              <span className="text-[11px] font-medium text-[#64748B] dark:text-[#8FA1BA]">Member Since</span>
              <p className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] mt-1">
                {createdDate}
              </p>
            </div>
          </div>

          {profileStatus && (
            <div
              role="status"
              className={`flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-xs font-medium border ${
                profileStatus.type === 'success'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
                  : 'bg-red-500/10 border-red-500/30 text-red-700 dark:text-red-300'
              }`}
            >
              {profileStatus.type === 'success' ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <AlertCircle className="w-4 h-4 shrink-0" />}
              <span>{profileStatus.msg}</span>
            </div>
          )}

          <div className="flex justify-end">
            <button type="submit" disabled={profileSaving} className="btn-primary text-xs px-4 py-2">
              {profileSaving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
              <span>{profileSaving ? 'Saving...' : 'Save Profile'}</span>
            </button>
          </div>
        </form>

        {/* Change Password Card */}
        <form
          onSubmit={handleChangePassword}
          className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4"
        >
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                Change Password
              </h2>
              <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                Use at least 8 characters. Your password is stored as a secure hash.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setShowPasswords((prev) => !prev)}
              aria-label={showPasswords ? 'Hide password fields' : 'Show password fields'}
              className="p-2 rounded-lg text-[#64748B] hover:text-[#172033] dark:text-[#8FA1BA] dark:hover:text-white border border-[#DCE3ED] dark:border-[#243247]"
            >
              {showPasswords ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
            </button>
          </div>

          <div className="space-y-3">
            <div>
              <label htmlFor="settings-current-pw" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                Current Password
              </label>
              <input
                id="settings-current-pw"
                type={showPasswords ? 'text' : 'password'}
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                required
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3.5 py-2 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label htmlFor="settings-new-pw" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                  New Password
                </label>
                <input
                  id="settings-new-pw"
                  type={showPasswords ? 'text' : 'password'}
                  value={newPassword}
                  onChange={(e) => setNewPassword(e.target.value)}
                  minLength={8}
                  required
                  className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3.5 py-2 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                />
              </div>
              <div>
                <label htmlFor="settings-confirm-pw" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                  Confirm New Password
                </label>
                <input
                  id="settings-confirm-pw"
                  type={showPasswords ? 'text' : 'password'}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  minLength={8}
                  required
                  className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3.5 py-2 text-sm text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                />
              </div>
            </div>
          </div>

          {passwordStatus && (
            <div
              role="status"
              className={`flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-xs font-medium border ${
                passwordStatus.type === 'success'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
                  : 'bg-red-500/10 border-red-500/30 text-red-700 dark:text-red-300'
              }`}
            >
              {passwordStatus.type === 'success' ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <AlertCircle className="w-4 h-4 shrink-0" />}
              <span>{passwordStatus.msg}</span>
            </div>
          )}

          <div className="flex justify-end">
            <button type="submit" disabled={passwordSaving} className="btn-secondary text-xs px-4 py-2">
              {passwordSaving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : null}
              <span>{passwordSaving ? 'Updating...' : 'Update Password'}</span>
            </button>
          </div>
        </form>
      </div>

      {/* Danger Zone: Delete Account */}
      <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-red-500/30 p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <div>
          <h3 className="text-sm font-bold text-red-600 dark:text-red-400">
            Delete Account &amp; All Data
          </h3>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1 max-w-2xl">
            Permanently deletes your account, saved interviews, transcripts, uploaded resumes, and recorded audio/video files. This action cannot be undone.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowDeleteModal(true)}
          className="shrink-0 px-4 py-2.5 rounded-lg border border-red-500/40 bg-red-500/10 hover:bg-red-500/20 text-red-600 dark:text-red-300 text-xs font-semibold transition-colors"
        >
          Delete Account
        </button>
      </div>

      {showDeleteModal && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="delete-account-title"
          onKeyDown={(e) => {
            if (e.key === 'Escape') {
              setShowDeleteModal(false);
              setDeleteError('');
            }
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
        >
          <form
            onSubmit={handleDeleteAccount}
            className="w-full max-w-md rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-2xl space-y-4"
          >
            <h3 id="delete-account-title" className="text-base font-bold text-red-600 dark:text-red-400">
              Confirm Permanent Account Deletion
            </h3>
            <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              This will permanently erase your account, all interview sessions, transcripts, and stored recordings. Type <strong>DELETE</strong> and enter your password to proceed.
            </p>
            <div>
              <label htmlFor="delete-confirm-word" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                Type DELETE to confirm
              </label>
              <input
                id="delete-confirm-word"
                type="text"
                autoFocus
                value={deleteConfirmText}
                onChange={(e) => setDeleteConfirmText(e.target.value)}
                placeholder="DELETE"
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
            <div>
              <label htmlFor="delete-confirm-pw" className="block text-xs font-semibold text-[#172033] dark:text-[#A6B4C8] mb-1">
                Current Password
              </label>
              <input
                id="delete-confirm-pw"
                type="password"
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
                className="w-full rounded-xl border border-[#CBD5E1] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/65 px-3 py-2 text-sm text-[#172033] dark:text-[#E6F0FF]"
              />
            </div>
            {deleteError && (
              <p role="alert" className="text-xs text-red-600 dark:text-red-400 font-medium">
                {deleteError}
              </p>
            )}
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => {
                  setShowDeleteModal(false);
                  setDeleteError('');
                  setDeletePassword('');
                  setDeleteConfirmText('');
                }}
                className="btn-secondary text-xs px-4 py-2"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={deletingAccount}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold disabled:opacity-50"
              >
                {deletingAccount ? 'Deleting...' : 'Permanently Delete'}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}

