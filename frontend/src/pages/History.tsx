import { useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Calendar,
  Clock,
  ArrowRight,
  Trash2,
  PlayCircle,
  Search,
  CheckCircle2,
  FileText,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react';
import api from '../lib/api';
import { LoaderOne } from '../components/ui/loader-one';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';

type BaseInterviewItem = {
  id: number;
  created_at?: string;
  duration?: string;
  overall_score?: number | null;
};

type DetailedInterview = {
  id: number;
  created_at?: string;
  duration?: string;
  overall_score?: number | null;
  target_role?: string;
  experience_level?: string;
  assessment_coverage?: {
    total_answers?: number;
    evaluated_answers?: number;
  };
};

type EnrichedSession = {
  id: number;
  created_at?: string;
  duration: string;
  overall_score: number | null;
  target_role: string;
  experience_level: string;
  evaluated_answers: number | null;
  total_answers: number | null;
  is_completed: boolean;
};

type StatusFilter = 'all' | 'completed' | 'in_progress';
type DateRangeFilter = 'all' | '7d' | '30d' | '90d';
type SortOption = 'newest' | 'oldest' | 'highest' | 'lowest';

const PAGE_SIZE = 8;

export default function History() {
  const [sessions, setSessions] = useState<EnrichedSession[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState('');
  const [deleteError, setDeleteError] = useState('');
  const [deletingInterviewId, setDeletingInterviewId] = useState<number | null>(null);

  const [searchQuery, setSearchQuery] = useState('');
  const [roleFilter, setRoleFilter] = useState<string>('all');
  const [dateFilter, setDateFilter] = useState<DateRangeFilter>('all');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('all');
  const [sortBy, setSortBy] = useState<SortOption>('newest');
  const [currentPage, setCurrentPage] = useState(1);

  const navigate = useNavigate();

  useEffect(() => {
    let active = true;

    const fetchHistory = async () => {
      try {
        const res = await api.get<BaseInterviewItem[] | { interviews: BaseInterviewItem[] }>('/interviews/');
        const baseList = Array.isArray(res.data) ? res.data : res.data?.interviews || [];

        const detailResults = await Promise.allSettled(
          baseList.slice(0, 30).map((item) => api.get<DetailedInterview>(`/interviews/${item.id}`))
        );

        if (!active) return;

        const detailMap = new Map<number, DetailedInterview>();
        detailResults.forEach((result) => {
          if (result.status === 'fulfilled' && result.value.data?.id) {
            detailMap.set(result.value.data.id, result.value.data);
          }
        });

        const enriched: EnrichedSession[] = baseList.map((item) => {
          const detail = detailMap.get(item.id);
          const evaluated = detail?.assessment_coverage?.evaluated_answers ?? null;
          const total = detail?.assessment_coverage?.total_answers ?? null;
          const rawScore =
            detail?.overall_score !== undefined ? detail.overall_score : item.overall_score ?? null;
          const hasValidScore =
            rawScore !== null &&
            rawScore > 0 &&
            (evaluated === null || evaluated > 0);
          const isCompleted =
            hasValidScore || (evaluated !== null && total !== null && total > 0 && evaluated >= total);

          return {
            id: item.id,
            created_at: detail?.created_at || item.created_at,
            duration: detail?.duration || item.duration || 'Not measured',
            overall_score: hasValidScore ? rawScore : null,
            target_role: detail?.target_role?.trim() || '',
            experience_level: detail?.experience_level?.trim() || '',
            evaluated_answers: evaluated,
            total_answers: total,
            is_completed: isCompleted,
          };
        });

        setSessions(enriched);
      } catch {
        if (active) setError('Failed to load interview history.');
      } finally {
        if (active) setIsLoading(false);
      }
    };

    void fetchHistory();
    return () => {
      active = false;
    };
  }, []);

  const handleDeleteInterview = async (session: EnrichedSession) => {
    const label = session.target_role || `Mock Interview #${session.id}`;
    const confirmed = window.confirm(
      `Delete ${label} (#${session.id})? Its feedback and saved recordings will be permanently deleted.`
    );
    if (!confirmed) return;

    setDeletingInterviewId(session.id);
    setDeleteError('');
    try {
      await api.delete(`/interviews/${session.id}`);
      setSessions((current) => current.filter((item) => item.id !== session.id));
    } catch {
      setDeleteError(`Could not delete session #${session.id}. Please try again.`);
    } finally {
      setDeletingInterviewId(null);
    }
  };

  // Distinct real roles recorded across sessions
  const availableRoles = useMemo(() => {
    return Array.from(
      new Set(sessions.map((s) => s.target_role).filter((r) => r.length > 0))
    ).sort();
  }, [sessions]);

  const filteredSessions = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    const nowMs = Date.now();
    const cutoffMs =
      dateFilter === '7d'
        ? nowMs - 7 * 86400 * 1000
        : dateFilter === '30d'
        ? nowMs - 30 * 86400 * 1000
        : dateFilter === '90d'
        ? nowMs - 90 * 86400 * 1000
        : 0;

    return sessions
      .filter((s) => {
        if (statusFilter === 'completed' && !s.is_completed) return false;
        if (statusFilter === 'in_progress' && s.is_completed) return false;
        if (roleFilter !== 'all' && s.target_role !== roleFilter) return false;
        if (cutoffMs > 0) {
          const t = s.created_at ? new Date(s.created_at).getTime() : 0;
          if (!t || t < cutoffMs) return false;
        }
        if (!query) return true;
        return (
          s.target_role.toLowerCase().includes(query) ||
          s.experience_level.toLowerCase().includes(query) ||
          String(s.id).includes(query)
        );
      })
      .sort((a, b) => {
        if (sortBy === 'highest') {
          return (b.overall_score ?? -1) - (a.overall_score ?? -1);
        }
        if (sortBy === 'lowest') {
          return (a.overall_score ?? 99) - (b.overall_score ?? 99);
        }
        const timeA = a.created_at ? new Date(a.created_at).getTime() : 0;
        const timeB = b.created_at ? new Date(b.created_at).getTime() : 0;
        return sortBy === 'oldest' ? timeA - timeB : timeB - timeA;
      });
  }, [sessions, searchQuery, roleFilter, dateFilter, statusFilter, sortBy]);

  const totalPages = Math.max(1, Math.ceil(filteredSessions.length / PAGE_SIZE));
  const safePage = Math.min(currentPage, totalPages);
  const paginatedSessions = filteredSessions.slice(
    (safePage - 1) * PAGE_SIZE,
    safePage * PAGE_SIZE
  );

  const completedCount = sessions.filter((s) => s.is_completed).length;
  const scoredSessions = sessions.filter((s) => s.overall_score !== null);
  const avgScore =
    scoredSessions.length > 0
      ? scoredSessions.reduce((acc, s) => acc + (s.overall_score || 0), 0) / scoredSessions.length
      : null;
  const bestScore =
    scoredSessions.length > 0
      ? Math.max(...scoredSessions.map((s) => s.overall_score || 0))
      : null;

  if (isLoading) {
    return (
      <div className="py-16 flex items-center justify-center">
        <LoaderOne size="md" label="Loading your interview history..." />
      </div>
    );
  }

  if (error) {
    return (
      <div role="alert" className="p-6 rounded-xl bg-red-50 dark:bg-red-950/40 border border-red-200 dark:border-red-500/35 text-red-700 dark:text-red-300 text-sm">
        {error}
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-end md:justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">
            Your Interview <CanvasText text="History" />
          </h1>
          <p className="text-sm text-[#475569] dark:text-[#A6B4C8] mt-1">
            Track your progress across sessions and revisit detailed coaching reports.
          </p>
        </div>
        <button
          type="button"
          onClick={() => navigate('/practice')}
          className="inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-4 py-2.5 text-sm font-semibold transition-colors shrink-0 shadow-xs"
        >
          <PlayCircle className="w-4 h-4" />
          <span>New Practice Session</span>
        </button>
      </div>

      {/* 3 Summary Stat Cards (Real Data Only) */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Completed Sessions
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#172033] dark:text-[#E6F0FF]">{completedCount}</span>
            {sessions.length > completedCount && (
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">of {sessions.length} total</span>
            )}
          </div>
        </div>

        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Average Interview Score
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#172033] dark:text-[#E6F0FF]">
              {avgScore !== null ? `${Math.round(avgScore * 20)}%` : '--'}
            </span>
            {avgScore !== null && (
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">({avgScore.toFixed(1)} / 5.0)</span>
            )}
          </div>
        </div>

        <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
          <div className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA]">
            Best Recorded Score
          </div>
          <div className="mt-2 flex items-baseline gap-2">
            <span className="text-3xl font-bold text-[#2563EB] dark:text-[#7DB2FF]">
              {bestScore !== null ? `${Math.round(bestScore * 20)}%` : '--'}
            </span>
            {bestScore !== null && (
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">({bestScore.toFixed(1)} / 5.0)</span>
            )}
          </div>
        </div>
      </div>

      {deleteError && (
        <p role="alert" className="rounded-xl bg-red-50 border border-red-200 p-3.5 text-sm text-red-700">
          {deleteError}
        </p>
      )}

      {sessions.length === 0 ? (
        <div className="p-10 text-center bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-2xl shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] mb-3">
            <PlayCircle className="w-6 h-6" />
          </div>
          <h2 className="text-lg font-bold text-[#172033] dark:text-[#E6F0FF]">Start your first practice session</h2>
          <p className="text-sm text-[#64748B] dark:text-[#8FA1BA] mt-1 max-w-md mx-auto">
            Your completed mock interviews, rubric scores, transcripts, and coaching reports will appear here automatically.
          </p>
          <button
            type="button"
            onClick={() => navigate('/practice')}
            className="mt-5 inline-flex items-center gap-2 rounded-xl bg-[#3B82F6] hover:bg-[#3B82F6] text-white px-5 py-2.5 text-sm font-semibold transition-colors"
          >
            <span>Configure Practice Interview</span>
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      ) : (
        <>
          {/* Filter, Search & Sort Controls */}
          <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-4 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] space-y-3">
            <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
              <div className="relative flex-1 max-w-sm">
                <Search className="w-4 h-4 text-[#64748B] dark:text-[#8FA1BA] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setCurrentPage(1);
                  }}
                  placeholder="Search role or session #..."
                  aria-label="Search role or session number"
                  className="w-full pl-9 pr-3 py-2 text-sm border border-[#CBD5E1] dark:border-[#243247] rounded-xl bg-[#EDF2F8] dark:bg-[#172233]/65 text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                />
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                {availableRoles.length > 0 && (
                  <select
                    aria-label="Filter by role"
                    value={roleFilter}
                    onChange={(e) => {
                      setRoleFilter(e.target.value);
                      setCurrentPage(1);
                    }}
                    className="text-xs font-medium border border-[#CBD5E1] dark:border-[#243247] rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] px-3 py-2 bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                  >
                    <option value="all">All Roles</option>
                    {availableRoles.map((r) => (
                      <option key={r} value={r}>
                        {r}
                      </option>
                    ))}
                  </select>
                )}

                <select
                  aria-label="Filter by time period"
                  value={dateFilter}
                  onChange={(e) => {
                    setDateFilter(e.target.value as DateRangeFilter);
                    setCurrentPage(1);
                  }}
                  className="text-xs font-medium border border-[#CBD5E1] dark:border-[#243247] rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] px-3 py-2 bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                >
                  <option value="all">All Time</option>
                  <option value="7d">Last 7 Days</option>
                  <option value="30d">Last 30 Days</option>
                  <option value="90d">Last 3 Months</option>
                </select>

                <select
                  aria-label="Filter by status"
                  value={statusFilter}
                  onChange={(e) => {
                    setStatusFilter(e.target.value as StatusFilter);
                    setCurrentPage(1);
                  }}
                  className="text-xs font-medium border border-[#CBD5E1] dark:border-[#243247] rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] px-3 py-2 bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                >
                  <option value="all">All Statuses</option>
                  <option value="completed">Completed</option>
                  <option value="in_progress">In Progress</option>
                </select>

                <div className="inline-flex items-center gap-1.5">
                  <ArrowUpDown className="w-3.5 h-3.5 text-[#64748B] dark:text-[#8FA1BA]" />
                  <select
                    aria-label="Sort sessions"
                    value={sortBy}
                    onChange={(e) => {
                      setSortBy(e.target.value as SortOption);
                      setCurrentPage(1);
                    }}
                    className="text-xs font-medium border border-[#CBD5E1] dark:border-[#243247] rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] px-3 py-2 bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] focus:outline-none focus:ring-2 focus:ring-[#2563EB]"
                  >
                    <option value="newest">Newest First</option>
                    <option value="oldest">Oldest First</option>
                    <option value="highest">Highest Score</option>
                    <option value="lowest">Lowest Score</option>
                  </select>
                </div>
              </div>
            </div>
          </div>

          {filteredSessions.length === 0 ? (
            <div className="p-8 text-center bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-2xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] text-sm text-[#64748B] dark:text-[#8FA1BA]">
              No sessions match your active filters.
            </div>
          ) : (
            <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md border border-[#DCE3ED] dark:border-[#243247] rounded-2xl shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
              <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
              <div className="divide-y divide-[#DCE3ED] dark:divide-[#243247] rounded-2xl overflow-hidden">
                {paginatedSessions.map((session) => (
                  <div
                    key={session.id}
                    onClick={() => navigate(`/results/${session.id}`)}
                    className="p-5 sm:px-6 hover:bg-[#EDF2F8] dark:bg-[#172233]/65 cursor-pointer transition-colors flex flex-col lg:flex-row lg:items-center justify-between gap-4 group"
                  >
                    <div className="flex items-start gap-4 min-w-0">
                      <div className="hidden sm:flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF] font-bold text-xs">
                        #{session.id}
                      </div>

                      <div className="space-y-1 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-bold text-base text-[#172033] dark:text-[#E6F0FF] group-hover:text-[#2563EB] dark:text-[#7DB2FF] transition-colors">
                            {session.target_role || `Mock Interview #${session.id}`}
                          </span>
                          {session.experience_level && (
                            <span className="text-xs font-medium text-[#64748B] dark:text-[#8FA1BA] capitalize">
                              · {session.experience_level}
                            </span>
                          )}
                        </div>

                        <div className="flex flex-wrap items-center text-xs text-[#64748B] dark:text-[#8FA1BA] gap-x-4 gap-y-1">
                          <span className="inline-flex items-center gap-1.5">
                            <Calendar className="w-3.5 h-3.5" />
                            {session.created_at
                              ? new Date(session.created_at).toLocaleString(undefined, {
                                  month: 'short',
                                  day: 'numeric',
                                  year: 'numeric',
                                  hour: '2-digit',
                                  minute: '2-digit',
                                })
                              : 'Unknown date'}
                          </span>
                          <span className="inline-flex items-center gap-1.5">
                            <Clock className="w-3.5 h-3.5" />
                            {session.duration}
                          </span>
                          {session.total_answers !== null && (
                            <span className="inline-flex items-center gap-1.5">
                              <FileText className="w-3.5 h-3.5" />
                              {session.evaluated_answers ?? 0} / {session.total_answers} questions
                            </span>
                          )}
                        </div>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center justify-between lg:justify-end gap-4 shrink-0">
                      <span
                        className={`inline-flex items-center gap-1 px-3 py-1 rounded-full text-xs font-semibold ${
                          session.is_completed
                            ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 text-[#2563EB] dark:text-[#7DB2FF]'
                            : 'bg-amber-50 text-amber-800 border border-amber-200'
                        }`}
                      >
                        {session.is_completed ? (
                          <>
                            <CheckCircle2 className="w-3.5 h-3.5" /> Completed
                          </>
                        ) : (
                          'In Progress'
                        )}
                      </span>

                      <div className="min-w-[76px] text-left lg:text-right">
                        <span className="block text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
                          {session.overall_score !== null
                            ? `${Math.round(session.overall_score * 20)}%`
                            : 'Pending'}
                        </span>
                        {session.overall_score !== null && (
                          <span className="text-[11px] text-[#64748B] dark:text-[#8FA1BA]">
                            {session.overall_score.toFixed(1)} / 5.0
                          </span>
                        )}
                      </div>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={(event) => {
                            event.stopPropagation();
                            navigate(`/results/${session.id}`);
                          }}
                          className="inline-flex items-center gap-1.5 rounded-xl dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] border border-[#CBD5E1] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md px-3.5 py-2 text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] group-hover:border-[#2563EB] group-hover:text-[#2563EB] dark:text-[#7DB2FF] transition-colors"
                        >
                          <span>View Details</span>
                          <ArrowRight className="w-3.5 h-3.5" />
                        </button>

                        <button
                          type="button"
                          aria-label={`Delete Mock Interview #${session.id}`}
                          title="Delete interview"
                          disabled={deletingInterviewId === session.id}
                          onClick={(event) => {
                            event.stopPropagation();
                            void handleDeleteInterview(session);
                          }}
                          className="rounded-xl p-2 text-[#94A3B8] hover:bg-red-50 hover:text-red-600 disabled:cursor-wait disabled:opacity-50 transition-colors"
                        >
                          <Trash2 className="h-4 w-4" />
                        </button>
                      </div>
                    </div>
                  </div>
                ))}
              </div>

              {/* Footer & Pagination */}
              <div className="px-6 py-3.5 bg-[#EDF2F8] dark:bg-[#172233]/65 border-t border-[#DCE3ED] dark:border-[#243247] flex flex-col sm:flex-row sm:items-center justify-between gap-3 text-xs text-[#64748B] dark:text-[#8FA1BA]">
                <span>
                  Showing {(safePage - 1) * PAGE_SIZE + 1}–
                  {Math.min(safePage * PAGE_SIZE, filteredSessions.length)} of{' '}
                  {filteredSessions.length} {filteredSessions.length === 1 ? 'session' : 'sessions'}
                </span>

                {totalPages > 1 && (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={safePage <= 1}
                      onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#CBD5E1] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] disabled:opacity-40"
                    >
                      <ChevronLeft className="w-3.5 h-3.5" /> Prev
                    </button>
                    <span className="font-medium text-[#172033] dark:text-[#E6F0FF]">
                      Page {safePage} of {totalPages}
                    </span>
                    <button
                      type="button"
                      disabled={safePage >= totalPages}
                      onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border border-[#CBD5E1] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md text-[#172033] dark:text-[#E6F0FF] disabled:opacity-40"
                    >
                      Next <ChevronRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}
