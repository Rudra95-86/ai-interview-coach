import { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import {
  Camera,
  Mic,
  Lock,
  Download,
  FileText,
  Trash2,
  ExternalLink,
  Loader2,
  CheckCircle2,
  AlertCircle,
} from 'lucide-react';
import api from '../../lib/api';
import { GlowingEffect } from '../ui/glowing-effect';

interface SavedSessionItem {
  id: number;
  role?: string;
  job_title?: string;
  status: string;
  overall_score: number | null;
  created_at: string;
}

export default function PrivacyDataSection({ onRequestAccountDeletion }: { onRequestAccountDeletion: () => void }) {
  const [sessions, setSessions] = useState<SavedSessionItem[]>([]);
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [busyAction, setBusyAction] = useState('');
  const [feedback, setFeedback] = useState<{ type: 'success' | 'error'; msg: string } | null>(null);
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  const loadSessions = useCallback(async () => {
    setLoadingSessions(true);
    try {
      const res = await api.get('/interviews/');
      setSessions(Array.isArray(res.data) ? res.data : []);
    } catch {
      setSessions([]);
    } finally {
      setLoadingSessions(false);
    }
  }, []);

  useEffect(() => {
    void loadSessions();
  }, [loadSessions]);

  const triggerDownload = (filename: string, content: string, mimeType: string) => {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  const handleExportHistoryJson = async () => {
    setBusyAction('export_json');
    setFeedback(null);
    try {
      const res = await api.get('/auth/export-data');
      triggerDownload(
        `interview-history-${new Date().toISOString().slice(0, 10)}.json`,
        JSON.stringify(res.data, null, 2),
        'application/json'
      );
      setFeedback({ type: 'success', msg: 'Interview history exported as JSON.' });
    } catch {
      setFeedback({ type: 'error', msg: 'Could not export interview history.' });
    } finally {
      setBusyAction('');
    }
  };

  const handleDownloadTranscripts = async () => {
    setBusyAction('export_txt');
    setFeedback(null);
    try {
      const res = await api.get('/auth/export-data');
      const interviews = res.data?.interviews || [];
      if (!interviews.length) {
        setFeedback({ type: 'error', msg: 'No saved interview transcripts available to download.' });
        setBusyAction('');
        return;
      }
      const lines: string[] = [];
      for (const item of interviews) {
        lines.push(`=== Interview #${item.interview_id} (${item.created_at || 'Unknown date'}) | Score: ${item.overall_score ?? 'N/A'} ===`);
        for (const ans of item.answers || []) {
          lines.push(`Q: ${ans.question_text}`);
          lines.push(`Transcript: ${ans.transcript || '(No transcript recorded)'}`);
          lines.push('');
        }
        lines.push('');
      }
      triggerDownload(
        `interview-transcripts-${new Date().toISOString().slice(0, 10)}.txt`,
        lines.join('\n'),
        'text/plain;charset=utf-8'
      );
      setFeedback({ type: 'success', msg: 'Interview transcripts downloaded.' });
    } catch {
      setFeedback({ type: 'error', msg: 'Could not download interview transcripts.' });
    } finally {
      setBusyAction('');
    }
  };

  const handleDeleteSession = async (id: number) => {
    setBusyAction(`del_${id}`);
    setFeedback(null);
    try {
      await api.delete(`/interviews/${id}`);
      setSessions((prev) => prev.filter((s) => s.id !== id));
      setFeedback({ type: 'success', msg: `Interview #${id} and its recordings were permanently deleted.` });
    } catch {
      setFeedback({ type: 'error', msg: `Could not delete interview #${id}.` });
    } finally {
      setBusyAction('');
    }
  };

  const handleDeleteAllHistory = async () => {
    setBusyAction('del_all');
    setFeedback(null);
    try {
      const res = await api.delete('/interviews/history/all');
      const count = res.data?.deleted_interviews ?? 0;
      setSessions([]);
      setConfirmClearAll(false);
      setFeedback({ type: 'success', msg: `Deleted ${count} interview session(s) and associated recordings.` });
    } catch {
      setFeedback({ type: 'error', msg: 'Could not delete interview history.' });
    } finally {
      setBusyAction('');
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        {/* Preserved Privacy & Fair Assessment Commitments */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Privacy &amp; Fair Assessment Commitments
            </h2>
          </div>

          <div className="space-y-3 text-sm text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
            <div className="flex items-start gap-3 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4">
              <Camera className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-1" />
              <div>
                <p className="font-semibold text-[#172033] dark:text-[#E6F0FF]">Non-evaluative Camera Framing</p>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                  Camera observations check framing visibility and lighting quality only. Facial appearance or expressions never affect your interview score.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4">
              <Mic className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-1" />
              <div>
                <p className="font-semibold text-[#172033] dark:text-[#E6F0FF]">Editable Transcripts &amp; Local Grading</p>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                  You can inspect and correct any speech-to-text transcript after your session and re-evaluate your answer immediately.
                </p>
              </div>
            </div>

            <div className="flex items-start gap-3 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4">
              <Lock className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-1" />
              <div>
                <p className="font-semibold text-[#172033] dark:text-[#E6F0FF]">Full Session Control</p>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
                  You can permanently delete any past interview session and its associated recordings at any time.
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Data Management Actions Card */}
        <div className="relative bg-white/90 dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-4">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">Data Export &amp; Deletion</h2>
            <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
              Download your interview transcripts, export full session JSON, or permanently delete saved data.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <button
              type="button"
              onClick={handleDownloadTranscripts}
              disabled={Boolean(busyAction)}
              className="btn-secondary text-xs py-2.5 justify-start px-3.5"
            >
              {busyAction === 'export_txt' ? <Loader2 className="w-4 h-4 animate-spin" /> : <FileText className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />}
              <span>Download Transcripts (.txt)</span>
            </button>

            <button
              type="button"
              onClick={handleExportHistoryJson}
              disabled={Boolean(busyAction)}
              className="btn-secondary text-xs py-2.5 justify-start px-3.5"
            >
              {busyAction === 'export_json' ? <Loader2 className="w-4 h-4 animate-spin" /> : <Download className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF]" />}
              <span>Export History (.json)</span>
            </button>

            <button
              type="button"
              onClick={() => setConfirmClearAll(true)}
              disabled={Boolean(busyAction) || sessions.length === 0}
              className="px-3.5 py-2.5 rounded-lg border border-red-500/35 bg-red-500/10 hover:bg-red-500/20 text-red-600 dark:text-red-300 text-xs font-semibold flex items-center gap-2 disabled:opacity-50"
            >
              <Trash2 className="w-4 h-4" />
              <span>Delete All History</span>
            </button>

            <button
              type="button"
              onClick={onRequestAccountDeletion}
              className="px-3.5 py-2.5 rounded-lg border border-red-500/35 bg-red-500/10 hover:bg-red-500/20 text-red-600 dark:text-red-300 text-xs font-semibold flex items-center gap-2"
            >
              <Trash2 className="w-4 h-4" />
              <span>Request Account Deletion</span>
            </button>
          </div>

          {feedback && (
            <div
              role="status"
              className={`flex items-center gap-2 rounded-xl px-3.5 py-2.5 text-xs font-medium border ${
                feedback.type === 'success'
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-700 dark:text-emerald-300'
                  : 'bg-red-500/10 border-red-500/30 text-red-700 dark:text-red-300'
              }`}
            >
              {feedback.type === 'success' ? <CheckCircle2 className="w-4 h-4 shrink-0" /> : <AlertCircle className="w-4 h-4 shrink-0" />}
              <span>{feedback.msg}</span>
            </div>
          )}

          {/* Saved Sessions Mini-List */}
          <div className="pt-2 space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#172033] dark:text-[#E6F0FF]">
                Saved Interview Sessions ({sessions.length})
              </span>
              <Link to="/history" className="text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] hover:underline inline-flex items-center gap-1">
                <span>View Full History</span>
                <ExternalLink className="w-3 h-3" />
              </Link>
            </div>

            {loadingSessions ? (
              <div className="text-xs text-[#64748B] dark:text-[#8FA1BA] py-3">Loading saved sessions...</div>
            ) : sessions.length === 0 ? (
              <div className="rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] p-4 text-xs text-[#64748B] dark:text-[#8FA1BA]">
                No saved interview sessions on this account.
              </div>
            ) : (
              <div className="max-h-56 overflow-y-auto space-y-2 pr-1">
                {sessions.slice(0, 8).map((s) => (
                  <div
                    key={s.id}
                    className="flex items-center justify-between gap-3 rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 border border-[#DCE3ED] dark:border-[#243247] px-3.5 py-2.5"
                  >
                    <div className="min-w-0">
                      <Link
                        to={`/results/${s.id}`}
                        className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] hover:text-[#2563EB] dark:hover:text-[#60A5FA] truncate block"
                      >
                        #{s.id} · {s.job_title || s.role || 'Mock Interview'}
                      </Link>
                      <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                        {new Date(s.created_at).toLocaleDateString()} · Score: {s.overall_score ?? 'N/A'}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => handleDeleteSession(s.id)}
                      disabled={busyAction === `del_${s.id}`}
                      aria-label={`Delete interview ${s.id} and its recordings`}
                      className="p-1.5 rounded-lg text-[#64748B] hover:text-red-600 dark:text-[#8FA1BA] dark:hover:text-red-400"
                    >
                      {busyAction === `del_${s.id}` ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Trash2 className="w-3.5 h-3.5" />}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {confirmClearAll && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="clear-history-title"
          onKeyDown={(e) => {
            if (e.key === 'Escape') setConfirmClearAll(false);
          }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
        >
          <div className="w-full max-w-md rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-2xl space-y-4">
            <h3 id="clear-history-title" className="text-base font-bold text-red-600 dark:text-red-400">
              Delete All Interview History?
            </h3>
            <p className="text-xs text-[#475569] dark:text-[#A6B4C8] leading-relaxed">
              This permanently removes all {sessions.length} saved interview session(s), transcripts, and recorded audio/video files from the server. This cannot be undone.
            </p>
            <div className="flex justify-end gap-2">
              <button type="button" autoFocus onClick={() => setConfirmClearAll(false)} className="btn-secondary text-xs px-4 py-2">
                Cancel
              </button>
              <button
                type="button"
                onClick={handleDeleteAllHistory}
                disabled={busyAction === 'del_all'}
                className="px-4 py-2 rounded-lg bg-red-600 hover:bg-red-700 text-white text-xs font-semibold"
              >
                {busyAction === 'del_all' ? 'Deleting...' : 'Delete All History'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

