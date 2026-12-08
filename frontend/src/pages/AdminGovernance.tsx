import { ShieldCheck, Info } from 'lucide-react';
import { ModelValidationDashboard } from '../components/results/ModelValidationDashboard';
import { GlowingEffect } from '../components/ui/glowing-effect';
import { CanvasText } from '../components/ui/canvas-text';

export default function AdminGovernance() {
  return (
    <div className="space-y-6">
      <div>
        <div className="inline-flex items-center gap-1.5 rounded-full bg-[#DCE8FA] dark:bg-[#1746A2]/20 px-3 py-1 text-xs font-semibold text-[#2563EB] dark:text-[#7DB2FF] mb-2">
          <ShieldCheck className="w-3.5 h-3.5" />
          Internal Administration &amp; Research
        </div>
        <h1 className="text-2xl sm:text-3xl font-bold text-[#172033] dark:text-[#E6F0FF] tracking-tight">
          Model Governance &amp; <CanvasText text="Validation" />
        </h1>
        <p className="text-sm text-[#475569] dark:text-[#A6B4C8] mt-1 max-w-3xl">
          Dedicated engineering workspace for Random Forest provenance checks, dataset collection readiness, and experimental CNN evaluation metrics. These diagnostics are strictly isolated from the candidate experience.
        </p>
      </div>

      <div className="relative rounded-xl border border-[#DCE3ED] dark:border-[#243247] bg-white dark:bg-[#101722]/80 backdrop-blur-md p-4 text-xs text-[#475569] dark:text-[#A6B4C8] flex items-start gap-2.5 shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
        <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
        <Info className="w-4 h-4 text-[#2563EB] dark:text-[#7DB2FF] shrink-0 mt-0.5" />
        <span>
          <strong className="text-[#172033] dark:text-[#E6F0FF]">Candidate Scoring Isolation:</strong> Candidate interview scores use the deterministic 4-dimension rubric (Substance 35%, Relevance 25%, Supporting Detail 25%, Clarity 15%) or optional Gemini AI verification. Experimental models and facial expression outputs have 0% weight in candidate scoring.
        </span>
      </div>

      <ModelValidationDashboard />
    </div>
  );
}

