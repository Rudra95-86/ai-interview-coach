import React from 'react';
import {
  Gauge,
  MessageSquare,
  Clock,
  HelpCircle,
} from 'lucide-react';
import { GlowingEffect } from '../ui/glowing-effect';

interface QuestionPace {
  index: number;
  wpm: number | null;
  duration: number | null;
  fillerCount: number;
}

interface CommunicationAnalyticsProps {
  averageWpm: number | null;
  totalFillers: number;
  totalDurationSeconds: number;
  questionsPace: QuestionPace[];
  confidenceScore?: number | null;
  speechAnalysis?: {
    speech_pause_ratio?: number | null;
    speech_pitch_variance?: number | null;
    speech_energy_variance?: number | null;
  };
}

export const CommunicationAnalytics: React.FC<CommunicationAnalyticsProps> = ({
  averageWpm,
  totalFillers,
  totalDurationSeconds,
  questionsPace,
}) => {
  const formatMinutes = (secs: number) => {
    const mins = Math.floor(secs / 60);
    const remainder = Math.round(secs % 60);
    return mins > 0 ? `${mins}m ${remainder}s` : `${remainder}s`;
  };

  const getPaceStatus = (wpm: number | null) => {
    if (wpm === null) return { text: 'Not measured', color: 'text-[#64748B] dark:text-[#8FA1BA]' };
    if (wpm < 110) return { text: 'Measured pace (under 110 WPM)', color: 'text-amber-800 dark:text-amber-300' };
    if (wpm <= 165) return { text: 'Conversational pace (120–160 WPM)', color: 'text-[#2563EB] dark:text-[#7DB2FF]' };
    return { text: 'Brisk delivery (>165 WPM)', color: 'text-[#172033] dark:text-[#E6F0FF]' };
  };

  const paceInfo = getPaceStatus(averageWpm);
  const measuredQuestions = questionsPace.filter((q) => q.duration !== null && q.duration > 0);

  return (
    <div className="relative bg-white dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between h-full">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247] mb-4">
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Delivery &amp; Pacing Observations
            </h2>
          </div>
          <span className="text-xs text-[#64748B] dark:text-[#8FA1BA]">Measured from transcripts &amp; audio</span>
        </div>

        <div className="grid gap-3 sm:grid-cols-3 mb-4">
          <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5">
            <div className="flex items-center justify-between text-[#64748B] dark:text-[#8FA1BA] mb-1">
              <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Speaking Pace</span>
              <Gauge className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF]">
                {averageWpm !== null ? Math.round(averageWpm) : '--'}
              </span>
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA] font-medium">WPM</span>
            </div>
            <p className={`text-xs font-medium mt-1 leading-snug ${paceInfo.color}`}>
              {paceInfo.text}
            </p>
          </div>

          <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5">
            <div className="flex items-center justify-between text-[#64748B] dark:text-[#8FA1BA] mb-1">
              <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Filler Words</span>
              <MessageSquare className="h-3.5 w-3.5 text-amber-700" />
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF]">{totalFillers}</span>
              <span className="text-xs text-[#64748B] dark:text-[#8FA1BA] font-medium">detected</span>
            </div>
            <p className="text-xs text-[#475569] dark:text-[#A6B4C8] mt-1 leading-snug">
              {totalFillers === 0
                ? 'Clean delivery (0 fillers)'
                : totalFillers <= 5
                ? 'Minimal filler usage'
                : 'Try brief silent pauses'}
            </p>
          </div>

          <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5">
            <div className="flex items-center justify-between text-[#64748B] dark:text-[#8FA1BA] mb-1">
              <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Total Speaking Time</span>
              <Clock className="h-3.5 w-3.5 text-[#2563EB] dark:text-[#7DB2FF]" />
            </div>
            <div className="flex items-baseline gap-1.5">
              <span className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF]">
                {formatMinutes(totalDurationSeconds)}
              </span>
            </div>
            <p className="text-xs text-[#475569] dark:text-[#A6B4C8] mt-1 leading-snug">
              {totalDurationSeconds > 0
                ? `Across ${measuredQuestions.length} measured answers`
                : 'Duration not captured'}
            </p>
          </div>
        </div>

        {measuredQuestions.length > 0 && (
          <div className="mt-4 pt-3.5 border-t border-[#DCE3ED] dark:border-[#243247]">
            <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF] block mb-2">
              Pacing by Question
            </span>
            <div className="overflow-x-auto rounded-xl border border-[#DCE3ED] dark:border-[#243247]">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#EDF2F8] dark:bg-[#172233]/75 text-[#64748B] dark:text-[#8FA1BA] font-semibold border-b border-[#DCE3ED] dark:border-[#243247]">
                  <tr>
                    <th className="py-2 px-3">Question</th>
                    <th className="py-2 px-3">Duration</th>
                    <th className="py-2 px-3">Pace</th>
                    <th className="py-2 px-3">Fillers</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#DCE3ED] dark:divide-[#243247]">
                  {measuredQuestions.map((q) => {
                    const wpm = q.wpm !== null ? Math.round(q.wpm) : null;
                    return (
                      <tr key={q.index} className="hover:bg-[#EDF2F8] dark:bg-[#172233]/75">
                        <td className="py-2 px-3 font-semibold text-[#172033] dark:text-[#E6F0FF]">Q{q.index + 1}</td>
                        <td className="py-2 px-3 text-[#475569] dark:text-[#A6B4C8]">
                          {q.duration ? `${Math.round(q.duration)}s` : '--'}
                        </td>
                        <td className="py-2 px-3 font-medium text-[#172033] dark:text-[#E6F0FF]">
                          {wpm !== null ? `${wpm} WPM` : '--'}
                        </td>
                        <td className="py-2 px-3 text-[#475569] dark:text-[#A6B4C8]">{q.fillerCount}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      <div className="mt-4 pt-3 border-t border-[#DCE3ED] dark:border-[#243247] text-xs text-[#64748B] dark:text-[#8FA1BA] flex items-start gap-1.5 leading-relaxed">
        <HelpCircle className="h-3.5 w-3.5 text-[#94A3B8] shrink-0 mt-0.5" />
        <span>
          Delivery metrics help you notice speaking speed and filler habits; they do not penalize your content score.
        </span>
      </div>
    </div>
  );
};
