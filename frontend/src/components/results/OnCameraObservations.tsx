import React from 'react';
import {
  UserCheck,
  Compass,
  Sun,
  Users,
  HelpCircle,
  CheckCircle2,
  AlertTriangle,
} from 'lucide-react';
import { GlowingEffect } from '../ui/glowing-effect';

interface HeadPoseSummary {
  mean_pitch_deg?: number;
  mean_yaw_deg?: number;
  mean_roll_deg?: number;
}

interface VisualAnalysisData {
  status?: string;
  face_visibility_pct?: number;
  forward_orientation_pct?: number;
  camera_gaze_proxy_pct?: number;
  sampled_frames?: number;
  valid_frames?: number;
  lighting_condition?: string;
  multiple_faces_detected?: boolean;
  head_pose_summary?: HeadPoseSummary;
  cv_head_pose_variance?: number;
  message?: string;
}

interface OnCameraObservationsProps {
  visualData?: VisualAnalysisData | null;
  hasRecordings?: boolean;
}

export const OnCameraObservations: React.FC<OnCameraObservationsProps> = ({
  visualData,
  hasRecordings = false,
}) => {
  const isAnalyzed =
    Boolean(visualData) &&
    (visualData?.status === 'analyzed' ||
      visualData?.status === 'low_visibility' ||
      visualData?.status === 'validated' ||
      visualData?.status === 'degraded');

  const isQualityGood = visualData?.status === 'analyzed' || visualData?.status === 'validated';

  return (
    <div className="relative bg-white dark:bg-[#101722]/85 backdrop-blur-md rounded-2xl border border-[#DCE3ED] dark:border-[#243247] p-6 shadow-card dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)] flex flex-col justify-between h-full">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      <div>
        <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3.5 border-b border-[#DCE3ED] dark:border-[#243247] mb-4">
          <div>
            <h2 className="text-base font-bold text-[#172033] dark:text-[#E6F0FF]">
              Recording &amp; Camera Framing Quality
            </h2>
          </div>

          {isAnalyzed && (
            <span
              className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold border ${
                isQualityGood
                  ? 'bg-[#DCE8FA] dark:bg-[#1746A2]/20 border-[#BFDBFE] text-[#2563EB] dark:text-[#7DB2FF]'
                  : 'bg-amber-50 border-amber-200 text-amber-800'
              }`}
            >
              {isQualityGood ? (
                <>
                  <CheckCircle2 className="h-3 w-3" /> Clear Framing
                </>
              ) : (
                <>
                  <AlertTriangle className="h-3 w-3" /> Check Lighting / Framing
                </>
              )}
            </span>
          )}
        </div>

        {isAnalyzed && visualData ? (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between text-xs text-[#64748B] dark:text-[#8FA1BA] gap-2">
              <span>
                Checked <strong className="text-[#172033] dark:text-[#E6F0FF]">{visualData.valid_frames ?? visualData.sampled_frames ?? 0}</strong> of{' '}
                <strong className="text-[#172033] dark:text-[#E6F0FF]">{visualData.sampled_frames ?? 0}</strong> sampled frames
              </span>

              <div className="flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium ${
                    visualData.lighting_condition === 'acceptable' || !visualData.lighting_condition
                      ? 'bg-[#EDF2F8] dark:bg-[#172233]/75 border border-[#DCE3ED] dark:border-[#243247] text-[#334155] dark:text-[#A6B4C8]'
                      : 'bg-amber-50 border border-amber-200 text-amber-800'
                  }`}
                >
                  <Sun className="h-3 w-3" />
                  Lighting: {visualData.lighting_condition ?? 'acceptable'}
                </span>

                {visualData.multiple_faces_detected && (
                  <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-medium bg-amber-50 border border-amber-200 text-amber-800">
                    <Users className="h-3 w-3" /> Multiple people in frame
                  </span>
                )}
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5">
                <div className="flex items-center justify-between text-[#64748B] dark:text-[#8FA1BA] mb-1">
                  <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Frame Visibility</span>
                  <UserCheck className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                </div>
                <div className="flex items-baseline gap-1">
                  <span className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF]">
                    {visualData.face_visibility_pct !== undefined ? visualData.face_visibility_pct : '--'}
                  </span>
                  <span className="text-xs font-semibold text-[#64748B] dark:text-[#8FA1BA]">%</span>
                </div>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1">
                  Subject clearly visible inside camera frame
                </p>
              </div>

              <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-3.5">
                <div className="flex items-center justify-between text-[#64748B] dark:text-[#8FA1BA] mb-1">
                  <span className="text-xs font-semibold text-[#172033] dark:text-[#E6F0FF]">Forward Framing</span>
                  <Compass className="h-4 w-4 text-[#2563EB] dark:text-[#7DB2FF]" />
                </div>
                <div className="flex items-baseline gap-1">
                  <span className="text-2xl font-bold text-[#172033] dark:text-[#E6F0FF]">
                    {visualData.forward_orientation_pct !== undefined
                      ? visualData.forward_orientation_pct
                      : '--'}
                  </span>
                  <span className="text-xs font-semibold text-[#64748B] dark:text-[#8FA1BA]">%</span>
                </div>
                <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-1">
                  Steady camera-facing orientation during answers
                </p>
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-[#EDF2F8] dark:bg-[#172233]/75 p-4 text-xs text-[#64748B] dark:text-[#8FA1BA] leading-relaxed">
            {hasRecordings
              ? 'Video recordings are saved for replay in each answer below. Framing quality checks were not run for this session.'
              : 'No webcam recordings were submitted for this session.'}
          </div>
        )}
      </div>

      <div className="mt-4 pt-3 border-t border-[#DCE3ED] dark:border-[#243247] text-xs text-[#64748B] dark:text-[#8FA1BA] flex items-start gap-1.5 leading-relaxed">
        <HelpCircle className="h-3.5 w-3.5 text-[#94A3B8] shrink-0 mt-0.5" />
        <span>
          <strong className="text-[#172033] dark:text-[#E6F0FF]">Non-evaluative check:</strong> Framing and lighting observations help you prepare your camera setup. They never affect your interview score.
        </span>
      </div>
    </div>
  );
};
