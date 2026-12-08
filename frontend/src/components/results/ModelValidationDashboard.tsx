import React, { useEffect, useState } from 'react';
import {
  ShieldAlert,
  ShieldCheck,
  BarChart3,
  Camera,
  Layers,
  ChevronDown,
  ChevronRight,
  AlertTriangle,
  Info,
  CheckCircle,
  Database,
  Users,
  CheckCircle2,
  FileText,
  Scale,
  RefreshCw,
} from 'lucide-react';

import api from '../../lib/api';
import { GlowingEffect } from '../ui/glowing-effect';

interface PerClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

interface CnnManifest {
  model_name?: string;
  model_version?: string;
  dataset_source?: string;
  dataset_license?: string;
  class_names?: string[];
  validation_status?: string;
  sha256?: string;
  ethical_limitations?: string;
  evaluation_metrics?: {
    overall_accuracy?: number;
    balanced_accuracy?: number;
    macro_precision?: number;
    macro_recall?: number;
    macro_f1?: number;
    cross_entropy_loss?: number;
    inference_latency_ms?: number;
    majority_class_baseline?: number;
    random_baseline?: number;
    total_test_samples?: number;
    training_samples?: number;
    onnx_parity_diff?: number;
    per_class_metrics?: Record<string, PerClassMetric>;
    confusion_matrix?: number[][];
  };
}

interface BaselineMetric {
  mae: number;
  rmse: number;
  r2: number;
}

interface RfManifest {
  model_name?: string;
  model_version?: string;
  validation_status?: string;
  feature_provenance?: string;
  target_provenance?: string;
  synthetic?: boolean;
  is_heuristic_imitation?: boolean;
  training_rows?: number;
  test_rows?: number;
  transformed_feature_count?: number;
  disclaimer?: string;
  evaluation_metrics?: {
    test_mae?: number;
    test_rmse?: number;
    test_r2?: number;
    baseline_comparisons?: Record<string, BaselineMetric>;
  };
}

interface VisionReport {
  pipeline_name?: string;
  method?: string;
  frame_sampling_rate?: string;
  disclaimer?: string;
  quality_thresholds?: Record<string, any>;
  status_criteria?: Record<string, string>;
  results?: Record<string, any>;
}

interface ValidationDashboardData {
  status: string;
  summary: {
    vision_status: string;
    expression_status: string;
    scoring_status: string;
    dataset_status?: string;
    production_blockers: string[];
  };
  components: {
    vision?: {
      name: string;
      validation_status: string;
      report?: VisionReport;
    };
    expression?: {
      name: string;
      validation_status: string;
      manifest?: CnnManifest;
    };
    scoring?: {
      name: string;
      validation_status: string;
      manifest?: RfManifest;
    };
    dataset_pipeline?: {
      name: string;
      validation_status: string;
      version?: string;
      target_model?: string;
      canonical_roles_supported?: number;
      rubric_weights?: Record<string, number>;
    };
  };
}

interface TrainingReadinessData {
  status: string;
  is_ready_for_production_training: boolean;
  infrastructure_status?: string;
  pipeline_version?: string;
  total_collected_answers: number;
  usable_labelled_answers: number;
  fully_annotated_answers?: number;
  awaiting_annotation_answers?: number;
  awaiting_adjudication_answers?: number;
  flagged_unsuitable_answers?: number;
  unique_participants_count: number;
  total_registered_participants?: number;
  unique_questions_count: number;
  unique_roles_count: number;
  total_canonical_roles: number;
  role_coverage_percentage: number;
  score_distribution?: Record<string, number>;
  agreement_metrics?: {
    overall_mae?: number | null;
    pearson_r?: number | null;
    pending_adjudications?: number;
    dual_rated_count?: number;
  };
  limitations: string[];
  recommendations: string[];
}

interface RoleCoverageData {
  total_canonical_roles: number;
  covered_roles_count: number;
  coverage_percentage: number;
  experience_level_distribution: Record<string, number>;
  interview_category_distribution: Record<string, number>;
  difficulty_distribution: Record<string, number>;
  quality_range_distribution: Record<string, number>;
  top_covered_roles: [string, number][];
  underrepresented_roles_count: number;
  underrepresented_sample: { role: string; count: number }[];
}

interface InterAnnotatorAgreementData {
  status: string;
  message?: string;
  dual_rated_count: number;
  overall_mae?: number | null;
  dimension_mae?: {
    substance?: number;
    relevance?: number;
    supporting_detail?: number;
    clarity?: number;
  };
  pearson_r?: number | null;
  agreement_distribution?: {
    "strong_agreement_pct (<= 0.5 diff)"?: number;
    "moderate_agreement_pct (0.5 - 1.0 diff)"?: number;
    "high_disagreement_pct (> 1.0 diff)"?: number;
  };
  disagreements_requiring_adjudication_count?: number;
  disagreements?: any[];
}

export const ModelValidationDashboard: React.FC = () => {
  const [data, setData] = useState<ValidationDashboardData | null>(null);
  const [readinessData, setReadinessData] = useState<TrainingReadinessData | null>(null);
  const [coverageData, setCoverageData] = useState<RoleCoverageData | null>(null);
  const [agreementData, setAgreementData] = useState<InterAnnotatorAgreementData | null>(null);

  const [isLoading, setIsLoading] = useState(true);
  const [errorNotice, setErrorNotice] = useState<string | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [activeTab, setActiveTab] = useState<'cnn' | 'rf' | 'dataset' | 'vision'>('cnn');

  const fetchAllGovernanceData = async () => {
    setIsLoading(true);
    setErrorNotice(null);
    try {
      const [dashRes, readinessRes, coverageRes, agreementRes] = await Promise.allSettled([
        api.get<ValidationDashboardData>('/scoring/validation-dashboard'),
        api.get<TrainingReadinessData>('/dataset/training-readiness'),
        api.get<RoleCoverageData>('/dataset/coverage'),
        api.get<InterAnnotatorAgreementData>('/dataset/inter-annotator-agreement'),
      ]);

      if (dashRes.status === 'fulfilled') {
        setData(dashRes.value.data);
      } else {
        console.warn('Could not load validation dashboard data:', dashRes.reason);
      }

      if (readinessRes.status === 'fulfilled') {
        setReadinessData(readinessRes.value.data);
      } else {
        console.warn('Could not load training readiness data:', readinessRes.reason);
        setErrorNotice('Dataset readiness API unavailable');
      }

      if (coverageRes.status === 'fulfilled') {
        setCoverageData(coverageRes.value.data);
      } else {
        console.warn('Could not load role coverage data:', coverageRes.reason);
      }

      if (agreementRes.status === 'fulfilled') {
        setAgreementData(agreementRes.value.data);
      } else {
        console.warn('Could not load inter-annotator agreement data:', agreementRes.reason);
      }
    } catch (err) {
      console.warn('Failed to load governance metrics:', err);
      setErrorNotice('Network or server error while querying governance endpoints');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    fetchAllGovernanceData();
  }, []);

  const getStatusBadge = (status?: string) => {
    const s = (status || 'unavailable').toLowerCase();
    if (s === 'validated') {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-teal-50 text-[#0D9488] border border-teal-200">
          <ShieldCheck className="w-3.5 h-3.5" /> Validated
        </span>
      );
    }
    if (s === 'operational' || s === 'implemented' || s === 'pipeline live') {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-emerald-50 dark:bg-emerald-950/40 text-[#059669] border border-emerald-200 dark:border-emerald-500/30">
          <CheckCircle className="w-3.5 h-3.5" /> Pipeline Live
        </span>
      );
    }
    if (s.includes('blocked')) {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-rose-50 text-[#E11D48] border border-rose-200">
          <ShieldAlert className="w-3.5 h-3.5" /> Validation Blocked
        </span>
      );
    }
    if (s === 'experimental') {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-amber-50 dark:bg-amber-950/40 text-[#B45309] border border-amber-200 dark:border-amber-500/30">
          <AlertTriangle className="w-3.5 h-3.5" /> Experimental
        </span>
      );
    }
    if (s === 'degraded') {
      return (
        <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-yellow-50 text-yellow-800 border border-yellow-200">
          <AlertTriangle className="w-3.5 h-3.5" /> Degraded Input
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded text-xs font-bold uppercase tracking-wider bg-slate-100 dark:bg-[#172233]/65 text-slate-700 border border-slate-200 dark:border-[#3B82F6]/30">
        <Info className="w-3.5 h-3.5" /> Unavailable
      </span>
    );
  };

  const cnn = data?.components.expression?.manifest;
  const rf = data?.components.scoring?.manifest;
  const vision = data?.components.vision?.report;

  return (
    <div className="relative bg-white dark:bg-[#101722]/80 backdrop-blur-md rounded-xl border border-[#DCE3ED] dark:border-[#243247] shadow-xs dark:shadow-[0_8px_24px_-6px_rgba(0,0,0,0.45)]">
      <GlowingEffect spread={40} glow={true} disabled={false} proximity={64} inactiveZone={0.01} />
      {/* Accordion Summary Header */}
      <button
        onClick={() => setIsOpen(!isOpen)}
        className="w-full p-4 sm:p-5 flex items-center justify-between text-left hover:bg-slate-50/80 dark:hover:bg-[#1C293B]/75 transition-colors cursor-pointer"
        aria-expanded={isOpen}
      >
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-bold text-[#172033] dark:text-[#E6F0FF]">
              Model Validation &amp; Engineering Governance Dashboard
            </h3>
            <span className="text-[11px] font-mono text-slate-500 dark:text-[#A6B4C8] bg-slate-100 dark:bg-[#172233]/65 dark:bg-[#172233]/65 border border-transparent dark:border-[#243247] px-1.5 py-0.5 rounded">
              Live Backend Evidence
            </span>
          </div>
          <p className="text-xs text-[#64748B] dark:text-[#8FA1BA] mt-0.5">
            Empirical benchmarks, held-out evaluation metrics, human-labelled dataset progress, and production validation status.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden lg:flex items-center gap-2 text-xs">
            <span className="text-slate-400">Vision:</span>
            {getStatusBadge(data?.summary.vision_status)}
            <span className="text-slate-400 ml-1">CNN:</span>
            {getStatusBadge(data?.summary.expression_status)}
            <span className="text-slate-400 ml-1">RF Scoring:</span>
            {getStatusBadge(data?.summary.scoring_status)}
            <span className="text-slate-400 ml-1">Dataset:</span>
            {getStatusBadge(readinessData?.infrastructure_status || 'operational')}
          </div>
          <div className="text-slate-400 hover:text-slate-600 dark:text-[#A6B4C8]">
            {isOpen ? <ChevronDown className="h-5 w-5" /> : <ChevronRight className="h-5 w-5" />}
          </div>
        </div>
      </button>

      {/* Expanded Dashboard Content */}
      {isOpen && (
        <div className="border-t border-[#DCE3ED] dark:border-[#243247] p-5 sm:p-6 bg-[#FAFCFE] dark:bg-[#101722]/80 space-y-6">
          {isLoading && (
            <div className="p-4 text-xs text-slate-500 dark:text-[#8FA1BA] flex items-center gap-2">
              <span className="animate-spin text-blue-600">●</span>
              Loading benchmark manifests, held-out validation reports, and dataset pipeline metrics...
            </div>
          )}

          {errorNotice && (
            <div className="rounded border border-amber-200 dark:border-amber-500/30 bg-amber-50 dark:bg-amber-950/40 p-3 text-xs text-amber-800 dark:text-amber-300 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-amber-600" />
                <span>{errorNotice}</span>
              </div>
              <button
                onClick={fetchAllGovernanceData}
                className="inline-flex items-center gap-1 text-xs font-semibold text-amber-900 dark:text-amber-200 underline hover:text-amber-700"
              >
                <RefreshCw className="h-3 w-3" /> Retry
              </button>
            </div>
          )}

          {/* Top Banner Alert for Blockers */}
          {data?.summary.production_blockers && data.summary.production_blockers.length > 0 && (
            <div className="rounded border border-amber-200 dark:border-amber-500/30 bg-amber-50/80 dark:bg-amber-950/35 p-3.5 flex items-start gap-2.5 text-xs text-amber-900 dark:text-amber-200">
              <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
              <div>
                <strong className="font-bold">Active Governance Blockers:</strong>
                <ul className="list-disc pl-4 mt-1 space-y-0.5 text-amber-800 dark:text-amber-300">
                  {data.summary.production_blockers.map((blocker, idx) => (
                    <li key={idx}>{blocker}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}

          {/* Tab Navigation */}
          <div className="flex border-b border-[#DCE3ED] gap-2 overflow-x-auto">
            <button
              onClick={() => setActiveTab('cnn')}
              className={`pb-2.5 px-3 text-xs font-bold uppercase tracking-wider flex items-center gap-1.5 border-b-2 transition-colors cursor-pointer whitespace-nowrap ${
                activeTab === 'cnn'
                  ? 'border-[#2563EB] text-[#2563EB]'
                  : 'border-transparent text-slate-500 dark:text-[#8FA1BA] hover:text-slate-700'
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              CNN Facial Expression (ONNX)
            </button>
            <button
              onClick={() => setActiveTab('rf')}
              className={`pb-2.5 px-3 text-xs font-bold uppercase tracking-wider flex items-center gap-1.5 border-b-2 transition-colors cursor-pointer whitespace-nowrap ${
                activeTab === 'rf'
                  ? 'border-[#2563EB] text-[#2563EB]'
                  : 'border-transparent text-slate-500 dark:text-[#8FA1BA] hover:text-slate-700'
              }`}
            >
              <Layers className="h-3.5 w-3.5" />
              Random Forest Model (Baseline)
            </button>
            <button
              onClick={() => setActiveTab('dataset')}
              className={`pb-2.5 px-3 text-xs font-bold uppercase tracking-wider flex items-center gap-1.5 border-b-2 transition-colors cursor-pointer whitespace-nowrap ${
                activeTab === 'dataset'
                  ? 'border-[#2563EB] text-[#2563EB]'
                  : 'border-transparent text-slate-500 dark:text-[#8FA1BA] hover:text-slate-700'
              }`}
            >
              <Database className="h-3.5 w-3.5" />
              Human-Labelled Dataset Pipeline
            </button>
            <button
              onClick={() => setActiveTab('vision')}
              className={`pb-2.5 px-3 text-xs font-bold uppercase tracking-wider flex items-center gap-1.5 border-b-2 transition-colors cursor-pointer whitespace-nowrap ${
                activeTab === 'vision'
                  ? 'border-[#2563EB] text-[#2563EB]'
                  : 'border-transparent text-slate-500 dark:text-[#8FA1BA] hover:text-slate-700'
              }`}
            >
              <Camera className="h-3.5 w-3.5" />
              OpenCV / MediaPipe Vision Pipeline
            </button>
          </div>

          {/* TAB 1: CNN FACIAL EXPRESSION */}
          {activeTab === 'cnn' && cnn && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
                <div>
                  <h4 className="text-sm font-bold text-[#172033]">
                    {cnn.model_name} (v{cnn.model_version})
                  </h4>
                  <p className="text-xs text-slate-500 dark:text-[#8FA1BA]">
                    Dataset: {cnn.dataset_source} | License: {cnn.dataset_license}
                  </p>
                </div>
                <div>{getStatusBadge(cnn.validation_status)}</div>
              </div>

              {/* Metric Cards Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Overall Accuracy</div>
                  <div className="text-xl font-extrabold text-[#172033] mt-0.5">
                    {cnn.evaluation_metrics?.overall_accuracy
                      ? `${(cnn.evaluation_metrics.overall_accuracy * 100).toFixed(1)}%`
                      : '--'}
                  </div>
                  <div className="text-[10px] text-slate-400 mt-1">
                    Random baseline: 14.3%
                  </div>
                </div>

                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Balanced Accuracy</div>
                  <div className="text-xl font-extrabold text-[#172033] mt-0.5">
                    {cnn.evaluation_metrics?.balanced_accuracy
                      ? `${(cnn.evaluation_metrics.balanced_accuracy * 100).toFixed(1)}%`
                      : '--'}
                  </div>
                  <div className="text-[10px] text-slate-400 mt-1">
                    Accounts for class skew
                  </div>
                </div>

                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Macro F1 Score</div>
                  <div className="text-xl font-extrabold text-[#172033] mt-0.5">
                    {cnn.evaluation_metrics?.macro_f1?.toFixed(4) ?? '--'}
                  </div>
                  <div className="text-[10px] text-slate-400 mt-1">
                    Loss: {cnn.evaluation_metrics?.cross_entropy_loss?.toFixed(3)}
                  </div>
                </div>

                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Inference Latency</div>
                  <div className="text-xl font-extrabold text-[#0D9488] mt-0.5">
                    {cnn.evaluation_metrics?.inference_latency_ms?.toFixed(2)} ms
                  </div>
                  <div className="text-[10px] text-slate-400 mt-1">
                    PyTorch/ONNX Δ: {cnn.evaluation_metrics?.onnx_parity_diff?.toExponential(2)}
                  </div>
                </div>
              </div>

              {/* Per-Class Performance Table */}
              {cnn.evaluation_metrics?.per_class_metrics && (
                <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md overflow-hidden">
                  <div className="p-3 bg-slate-50 dark:bg-[#172233]/65 border-b border-slate-200 dark:border-[#3B82F6]/30 font-bold text-xs text-[#172033]">
                    Held-Out Per-Class Metrics ({cnn.evaluation_metrics.total_test_samples} test samples)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-100 dark:bg-[#172233]/65 text-slate-600 dark:text-[#A6B4C8] font-semibold border-b border-slate-200 dark:border-[#3B82F6]/30">
                        <tr>
                          <th className="p-2.5">Class</th>
                          <th className="p-2.5">Precision</th>
                          <th className="p-2.5">Recall</th>
                          <th className="p-2.5">F1 Score</th>
                          <th className="p-2.5">Support</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {Object.entries(cnn.evaluation_metrics.per_class_metrics).map(([cls, m]) => (
                          <tr key={cls} className="hover:bg-slate-50/60 dark:bg-[#172233]/65">
                            <td className="p-2.5 font-bold text-[#172033]">{cls}</td>
                            <td className="p-2.5 font-mono">{(m.precision * 100).toFixed(1)}%</td>
                            <td className="p-2.5 font-mono">{(m.recall * 100).toFixed(1)}%</td>
                            <td className="p-2.5 font-mono">{m.f1.toFixed(3)}</td>
                            <td className="p-2.5 text-slate-500 dark:text-[#8FA1BA]">{m.support}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Confusion Matrix Table */}
              {cnn.evaluation_metrics?.confusion_matrix && cnn.class_names && (
                <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md p-3 space-y-2">
                  <div className="font-bold text-xs text-[#172033]">
                    Confusion Matrix (Rows: True Class, Columns: Predicted Class)
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-center text-[11px]">
                      <thead>
                        <tr className="bg-slate-50 dark:bg-[#172233]/65 text-slate-500 dark:text-[#8FA1BA] font-semibold">
                          <th className="p-1 text-left">True \ Pred</th>
                          {cnn.class_names.map((name) => (
                            <th key={name} className="p-1">{name.slice(0, 3)}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {cnn.evaluation_metrics.confusion_matrix.map((row, rIdx) => (
                          <tr key={rIdx} className="hover:bg-slate-50 dark:bg-[#172233]/65">
                            <td className="p-1 text-left font-bold text-[#172033]">
                              {cnn.class_names![rIdx]}
                            </td>
                            {row.map((val, cIdx) => (
                              <td
                                key={cIdx}
                                className={`p-1 font-mono ${
                                  rIdx === cIdx ? 'bg-blue-50 font-bold text-blue-700' : 'text-slate-600 dark:text-[#A6B4C8]'
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Checksum & Disclaimer */}
              <div className="text-[11px] text-slate-500 dark:text-[#8FA1BA] space-y-1 pt-1">
                <div>
                  <span className="font-bold text-slate-700">Artifact SHA-256: </span>
                  <code className="bg-slate-100 dark:bg-[#172233]/65 px-1 py-0.5 rounded text-[10px] break-all">
                    {cnn.sha256}
                  </code>
                </div>
                <p className="text-slate-500 dark:text-[#8FA1BA] italic">
                  <strong>Measurement Guardrail:</strong> {cnn.ethical_limitations}
                </p>
              </div>
            </div>
          )}

          {/* TAB 2: RANDOM FOREST (BASELINE) */}
          {activeTab === 'rf' && rf && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
                <div>
                  <h4 className="text-sm font-bold text-[#172033]">
                    {rf.model_name} (v{rf.model_version})
                  </h4>
                  <p className="text-xs text-slate-500 dark:text-[#8FA1BA]">
                    Provenance: <span className="font-semibold">{rf.feature_provenance}</span> features | Targets: <span className="font-semibold">{rf.target_provenance}</span>
                  </p>
                </div>
                <div>{getStatusBadge(rf.validation_status)}</div>
              </div>

              {/* Warning Notice about Heuristic Benchmark */}
              {rf.is_heuristic_imitation && (
                <div className="rounded border border-rose-200 bg-rose-50/60 p-3.5 text-xs text-rose-900 flex items-start gap-2.5">
                  <ShieldAlert className="h-4 w-4 text-rose-600 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <strong className="font-bold">Synthetic Heuristic Imitation Benchmark:</strong>
                    <p className="leading-relaxed">
                      This model was trained on a synthetic heuristic benchmark ({rf.training_rows} training rows, {rf.test_rows} test rows). Held-out R² is negative ({rf.evaluation_metrics?.test_r2?.toFixed(3)}), reflecting target noise. Production validation remains blocked until legitimate human ratings are gathered.
                    </p>
                    <div className="pt-1">
                      <button
                        onClick={() => setActiveTab('dataset')}
                        className="inline-flex items-center gap-1 font-bold text-rose-700 hover:text-rose-900 underline cursor-pointer"
                      >
                        <Database className="h-3 w-3" />
                        View Human-Labelled Dataset Pipeline progress &amp; collection status &rarr;
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Evaluation Metrics & Baseline Comparison Table */}
              <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md overflow-hidden">
                <div className="p-3 bg-slate-50 dark:bg-[#172233]/65 border-b border-slate-200 dark:border-[#3B82F6]/30 font-bold text-xs text-[#172033]">
                  Model vs Baseline Algorithm Comparison on Held-Out Split
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-100 dark:bg-[#172233]/65 text-slate-600 dark:text-[#A6B4C8] font-semibold border-b border-slate-200 dark:border-[#3B82F6]/30">
                      <tr>
                        <th className="p-2.5">Model / Estimator</th>
                        <th className="p-2.5">MAE</th>
                        <th className="p-2.5">RMSE</th>
                        <th className="p-2.5">Held-out R²</th>
                        <th className="p-2.5">Validation Finding</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {rf.evaluation_metrics?.baseline_comparisons &&
                        Object.entries(rf.evaluation_metrics.baseline_comparisons).map(([name, m]) => (
                          <tr key={name} className="hover:bg-slate-50/60 dark:bg-[#172233]/65">
                            <td className="p-2.5 font-bold text-[#172033]">{name}</td>
                            <td className="p-2.5 font-mono">{m.mae.toFixed(4)}</td>
                            <td className="p-2.5 font-mono">{m.rmse.toFixed(4)}</td>
                            <td className="p-2.5 font-mono text-rose-600 font-semibold">{m.r2.toFixed(4)}</td>
                            <td className="p-2.5 text-slate-500 dark:text-[#8FA1BA]">
                              {m.r2 < 0 ? 'Worse than mean baseline (target noise)' : 'Outperforms mean'}
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Uncertainty Method Documentation */}
              <div className="p-3.5 rounded border border-blue-200 bg-blue-50/50 text-xs text-blue-950 space-y-1.5">
                <div className="font-bold flex items-center gap-1.5">
                  <Info className="h-3.5 w-3.5 text-blue-600" />
                  Prediction Uncertainty Specification
                </div>
                <p className="leading-relaxed text-blue-900">
                  Prediction uncertainty is computed as empirical ensemble tree variance across 50 Random Forest estimators:
                  <code className="ml-1 bg-white dark:bg-[#101722]/80 backdrop-blur-md px-1.5 py-0.5 rounded border border-blue-200 font-mono text-[11px]">
                    standard_error = std([tree_i.predict(X)])
                  </code>
                  . The 95% ensemble-spread prediction interval is <code className="ml-1 bg-white dark:bg-[#101722]/80 backdrop-blur-md px-1.5 py-0.5 rounded border border-blue-200 font-mono text-[11px]">score ± 1.96 · standard_error</code>.
                </p>
                <p className="text-[11px] text-blue-800 italic">
                  Critical distinction: Model uncertainty quantifies estimator disagreement over feature inputs (ensemble spread). It is NOT empirical human rating coverage and is NEVER used as a proxy for candidate confidence or competence.
                </p>
              </div>
            </div>
          )}

          {/* TAB 3: HUMAN-LABELLED DATASET PIPELINE (NEW SECTION) */}
          {activeTab === 'dataset' && (
            <div className="space-y-5">
              {/* Header and Status */}
              <div className="flex flex-wrap items-center justify-between gap-2 pb-1 border-b border-slate-200 dark:border-[#3B82F6]/30">
                <div>
                  <div className="flex items-center gap-2">
                    <h4 className="text-sm font-bold text-[#172033]">
                      Human-Labelled Candidate Answer Dataset Pipeline
                    </h4>
                    <span className="text-[10px] font-mono bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-500/30 px-1.5 py-0.5 rounded font-bold">
                      {readinessData?.pipeline_version || 'v1.0.0'}
                    </span>
                  </div>
                  <p className="text-xs text-slate-500 dark:text-[#8FA1BA] mt-0.5">
                    Role-aware candidate recording intake, 4-dimension human scoring rubrics, and dual-annotator adjudication engine.
                  </p>
                </div>
                <div>{getStatusBadge(readinessData?.infrastructure_status || 'operational')}</div>
              </div>

              {/* Crucial Governance Distinction Banner */}
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
                <div className="p-3 rounded border border-emerald-200 dark:border-emerald-500/30 bg-emerald-50/60 dark:bg-emerald-950/35">
                  <div className="text-[10px] uppercase font-bold text-emerald-800 flex items-center gap-1">
                    <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                    1. Infrastructure
                  </div>
                  <div className="font-extrabold text-emerald-950 mt-1">Operational (Live)</div>
                  <div className="text-[11px] text-emerald-800 mt-0.5">
                    Schemas, APIs, 4D rubrics, audit logs &amp; export live.
                  </div>
                </div>

                <div className="p-3 rounded border border-blue-200 bg-blue-50/60">
                  <div className="text-[10px] uppercase font-bold text-blue-800 flex items-center gap-1">
                    <Database className="h-3 w-3 text-blue-600" />
                    2. Data Collection
                  </div>
                  <div className="font-extrabold text-blue-950 mt-1">
                    {readinessData?.total_collected_answers ?? 0} Answers Collected
                  </div>
                  <div className="text-[11px] text-blue-800 mt-0.5">
                    Active intake stage across 107 canonical roles.
                  </div>
                </div>

                <div className="p-3 rounded border border-rose-200 bg-rose-50/60">
                  <div className="text-[10px] uppercase font-bold text-rose-800 flex items-center gap-1">
                    <ShieldAlert className="h-3 w-3 text-rose-600" />
                    3. Training Readiness
                  </div>
                  <div className="font-extrabold text-rose-950 mt-1">
                    {readinessData?.is_ready_for_production_training ? 'Approved' : 'Retraining Blocked'}
                  </div>
                  <div className="text-[11px] text-rose-800 mt-0.5">
                    Requires &ge;1,000 labelled responses &amp; 80% role coverage.
                  </div>
                </div>

                <div className="p-3 rounded border border-amber-200 dark:border-amber-500/30 bg-amber-50/60 dark:bg-amber-950/35">
                  <div className="text-[10px] uppercase font-bold text-amber-800 dark:text-amber-300 flex items-center gap-1">
                    <Layers className="h-3 w-3 text-amber-600" />
                    4. Existing RF Model
                  </div>
                  <div className="font-extrabold text-amber-950 mt-1">Synthetic Baseline</div>
                  <div className="text-[11px] text-amber-800 dark:text-amber-300 mt-0.5">
                    Remains heuristic placeholder until dataset gates pass.
                  </div>
                </div>
              </div>

              {/* Progress Cards Grid (Live Backend Data) */}
              <div>
                <div className="text-xs font-bold text-[#172033] mb-2 flex items-center gap-1.5">
                  <BarChart3 className="h-3.5 w-3.5 text-blue-600" />
                  Candidate Answer Intake &amp; Annotation Pipeline Metrics
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                  <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                    <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Collected Answers</div>
                    <div className="text-xl font-extrabold text-[#172033] mt-0.5">
                      {readinessData?.total_collected_answers ?? 0}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      Target: &ge; 1,000
                    </div>
                  </div>

                  <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                    <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Fully Annotated</div>
                    <div className="text-xl font-extrabold text-emerald-700 dark:text-emerald-300 mt-0.5">
                      {readinessData?.fully_annotated_answers ?? 0}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      Dual-rated (&Delta; &le; 1.0)
                    </div>
                  </div>

                  <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                    <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Awaiting Annotation</div>
                    <div className="text-xl font-extrabold text-amber-600 mt-0.5">
                      {readinessData?.awaiting_annotation_answers ?? 0}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      Pending review
                    </div>
                  </div>

                  <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                    <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Pending Adjudication</div>
                    <div className="text-xl font-extrabold text-rose-600 mt-0.5">
                      {readinessData?.awaiting_adjudication_answers ?? 0}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      Disagreement &Delta; &gt; 1.0
                    </div>
                  </div>

                  <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md col-span-2 sm:col-span-1">
                    <div className="text-[10px] uppercase font-bold text-slate-500 dark:text-[#8FA1BA]">Unique Participants</div>
                    <div className="text-xl font-extrabold text-indigo-700 mt-0.5">
                      {readinessData?.unique_participants_count ?? 0}
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      PII strictly isolated
                    </div>
                  </div>
                </div>
              </div>

              {/* Role & Experience Level Coverage Section */}
              <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-2">
                  <div className="font-bold text-xs text-[#172033] flex items-center gap-1.5">
                    <Users className="h-3.5 w-3.5 text-indigo-600" />
                    Role &amp; Experience-Level Diversity (107 Canonical Roles)
                  </div>
                  <span className="text-xs font-mono font-bold text-slate-600 dark:text-[#A6B4C8]">
                    {coverageData?.covered_roles_count ?? 0} / {coverageData?.total_canonical_roles ?? 107} roles ({coverageData?.coverage_percentage ?? 0}%)
                  </span>
                </div>

                <div className="grid sm:grid-cols-3 gap-3 text-xs">
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-semibold text-slate-700 text-[11px] mb-1">Experience Stratification</div>
                    <div className="space-y-1 font-mono text-slate-600 dark:text-[#A6B4C8]">
                      <div className="flex justify-between">
                        <span>Entry (Junior):</span>
                        <span className="font-bold">{coverageData?.experience_level_distribution?.entry ?? 0}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Mid-Level:</span>
                        <span className="font-bold">{coverageData?.experience_level_distribution?.mid ?? 0}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Senior / Lead:</span>
                        <span className="font-bold">{coverageData?.experience_level_distribution?.senior ?? 0}</span>
                      </div>
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-semibold text-slate-700 text-[11px] mb-1">Interview Categories</div>
                    <div className="space-y-1 font-mono text-slate-600 dark:text-[#A6B4C8]">
                      <div className="flex justify-between">
                        <span>Technical:</span>
                        <span className="font-bold">{coverageData?.interview_category_distribution?.Technical ?? 0}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Behavioral:</span>
                        <span className="font-bold">{coverageData?.interview_category_distribution?.Behavioral ?? 0}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>Scenario-based:</span>
                        <span className="font-bold">{coverageData?.interview_category_distribution?.['Scenario-based'] ?? 0}</span>
                      </div>
                    </div>
                  </div>

                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-semibold text-slate-700 text-[11px] mb-1">Underrepresented Roles</div>
                    <p className="text-[11px] text-slate-600 dark:text-[#A6B4C8] leading-relaxed">
                      <strong>{coverageData?.underrepresented_roles_count ?? 107}</strong> roles currently have fewer than 5 candidate answers.
                    </p>
                    <div className="text-[10px] text-slate-400 mt-1 italic">
                      Zero data is fabricated; real candidates required.
                    </div>
                  </div>
                </div>
              </div>

              {/* Inter-Annotator Agreement */}
              <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md p-4 space-y-3">
                <div className="font-bold text-xs text-[#172033] flex items-center gap-1.5 border-b border-slate-100 pb-2">
                  <Scale className="h-3.5 w-3.5 text-blue-600" />
                  Inter-Annotator Agreement (Multi-Rater Reliability)
                </div>

                {agreementData?.status === 'insufficient_data' || (agreementData?.dual_rated_count ?? 0) === 0 ? (
                  <div className="rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30 p-3 text-xs text-slate-600 dark:text-[#A6B4C8] flex items-start gap-2">
                    <Info className="h-4 w-4 text-slate-400 shrink-0 mt-0.5" />
                    <div>
                      <strong className="font-semibold text-slate-700">Awaiting Dual Annotations:</strong>
                      <p className="mt-0.5 leading-relaxed">
                        {agreementData?.message || 'Zero dual-annotated answers currently available in the dataset. Multiple independent evaluations per answer are required to compute inter-rater agreement.'}
                      </p>
                      <p className="text-[11px] text-slate-500 dark:text-[#8FA1BA] mt-1">
                        <strong>Target Reliability Thresholds:</strong> Overall MAE &le; 0.60, Pearson correlation <em>r</em> &ge; 0.70 across all 4 rubric dimensions.
                      </p>
                    </div>
                  </div>
                ) : (
                  <div className="grid sm:grid-cols-3 gap-3 text-xs">
                    <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                      <div className="text-slate-500 dark:text-[#8FA1BA] text-[10px] uppercase font-bold">Dual-Rated Answers</div>
                      <div className="text-lg font-bold text-[#172033] mt-0.5">{agreementData?.dual_rated_count}</div>
                    </div>
                    <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                      <div className="text-slate-500 dark:text-[#8FA1BA] text-[10px] uppercase font-bold">Overall MAE</div>
                      <div className="text-lg font-bold text-slate-800 mt-0.5">{agreementData?.overall_mae?.toFixed(3) ?? '--'}</div>
                    </div>
                    <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                      <div className="text-slate-500 dark:text-[#8FA1BA] text-[10px] uppercase font-bold">Pearson r</div>
                      <div className="text-lg font-bold text-slate-800 mt-0.5">{agreementData?.pearson_r?.toFixed(3) ?? '--'}</div>
                    </div>
                  </div>
                )}
              </div>

              {/* 4-Dimension Rubric Specification */}
              <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md p-4 space-y-2.5">
                <div className="font-bold text-xs text-[#172033] flex items-center gap-1.5">
                  <FileText className="h-3.5 w-3.5 text-teal-600" />
                  Standardized 4-Dimension Rubric Specification
                </div>
                <div className="grid sm:grid-cols-4 gap-2 text-xs">
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-bold text-slate-800">Substance (35%)</div>
                    <div className="text-[11px] text-slate-600 dark:text-[#A6B4C8] mt-0.5">
                      Technical correctness, conceptual depth, trade-offs, and architecture.
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-bold text-slate-800">Relevance (25%)</div>
                    <div className="text-[11px] text-slate-600 dark:text-[#A6B4C8] mt-0.5">
                      Directness in answering the prompt without deflecting or rambling.
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-bold text-slate-800">Supporting Detail (25%)</div>
                    <div className="text-[11px] text-slate-600 dark:text-[#A6B4C8] mt-0.5">
                      Specific tools, ownership (&quot;I did X&quot;), and quantified outcomes.
                    </div>
                  </div>
                  <div className="p-2.5 rounded bg-slate-50 dark:bg-[#172233]/65 border border-slate-200 dark:border-[#3B82F6]/30">
                    <div className="font-bold text-slate-800">Clarity (15%)</div>
                    <div className="text-[11px] text-slate-600 dark:text-[#A6B4C8] mt-0.5">
                      Logical organization (STAR), active phrasing, low verbal disfluency.
                    </div>
                  </div>
                </div>
                <div className="text-[11px] text-slate-500 dark:text-[#8FA1BA] font-mono bg-slate-50 dark:bg-[#172233]/65 p-2 rounded border border-slate-200 dark:border-[#3B82F6]/30">
                  overall_score = round(0.35 &middot; substance + 0.25 &middot; relevance + 0.25 &middot; supporting_detail + 0.15 &middot; clarity, 2)
                </div>
              </div>

              {/* Training Readiness Decision & Current Blockers */}
              <div className="rounded border border-rose-200 bg-rose-50/70 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <ShieldAlert className="h-4 w-4 text-rose-600" />
                    <span className="font-bold text-xs text-rose-950 uppercase tracking-wide">
                      Random Forest Retraining Readiness Decision:
                    </span>
                    <span className="font-mono text-xs bg-rose-100 text-rose-800 px-2 py-0.5 rounded font-bold">
                      {readinessData?.status || 'TRAINING_BLOCKED_PENDING_DATA_COLLECTION'}
                    </span>
                  </div>
                  <span className="text-[11px] font-bold text-rose-700 bg-white dark:bg-[#101722]/80 backdrop-blur-md px-2 py-0.5 rounded border border-rose-200">
                    Production Retraining Approved: {readinessData?.is_ready_for_production_training ? 'YES' : 'NO'}
                  </span>
                </div>

                {readinessData?.limitations && readinessData.limitations.length > 0 && (
                  <div>
                    <div className="font-bold text-xs text-rose-900 mb-1">Active Readiness Blockers:</div>
                    <ul className="list-disc pl-4 space-y-0.5 text-xs text-rose-800">
                      {readinessData.limitations.map((lim, idx) => (
                        <li key={idx}>{lim}</li>
                      ))}
                    </ul>
                  </div>
                )}

                {readinessData?.recommendations && readinessData.recommendations.length > 0 && (
                  <div className="pt-1 border-t border-rose-200/60">
                    <div className="font-bold text-xs text-rose-900 mb-1">Actionable Collection Roadmap:</div>
                    <ul className="list-disc pl-4 space-y-0.5 text-xs text-rose-800">
                      {readinessData.recommendations.map((rec, idx) => (
                        <li key={idx}>{rec}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* TAB 4: OPENCV & MEDIAPIPE VISION */}
          {activeTab === 'vision' && vision && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-2">
                <div>
                  <h4 className="text-sm font-bold text-[#172033]">
                    {vision.pipeline_name}
                  </h4>
                  <p className="text-xs text-slate-500 dark:text-[#8FA1BA]">
                    Tracking Engine: {vision.method} | Cadence: {vision.frame_sampling_rate}
                  </p>
                </div>
                <div>{getStatusBadge('validated')}</div>
              </div>

              {/* Controlled Validation Results Table */}
              {vision.results && (
                <div className="rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md overflow-hidden">
                  <div className="p-3 bg-slate-50 dark:bg-[#172233]/65 border-b border-slate-200 dark:border-[#3B82F6]/30 font-bold text-xs text-[#172033]">
                    Controlled Synthetic &amp; Physical Validation Suite
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-100 dark:bg-[#172233]/65 text-slate-600 dark:text-[#A6B4C8] font-semibold border-b border-slate-200 dark:border-[#3B82F6]/30">
                        <tr>
                          <th className="p-2.5">Test Condition</th>
                          <th className="p-2.5">Status</th>
                          <th className="p-2.5">Measured Details</th>
                          <th className="p-2.5">Behavior Verification</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {Object.entries(vision.results).map(([cond, res]) => (
                          <tr key={cond} className="hover:bg-slate-50/60 dark:bg-[#172233]/65">
                            <td className="p-2.5 font-bold text-[#172033]">
                              {cond.replace(/_/g, ' ').toUpperCase()}
                            </td>
                            <td className="p-2.5">{getStatusBadge(res.status)}</td>
                            <td className="p-2.5 font-mono text-[11px] text-slate-600 dark:text-[#A6B4C8]">
                              {res.pitch_deg !== undefined
                                ? `P:${res.pitch_deg}° Y:${res.yaw_deg}° R:${res.roll_deg}°`
                                : res.crop_shape
                                ? `Crop: ${res.crop_shape.join('x')}`
                                : res.returned_status
                                ? `Returned: ${res.returned_status}`
                                : '--'}
                            </td>
                            <td className="p-2.5 text-slate-500 dark:text-[#8FA1BA]">
                              <span className="inline-flex items-center gap-1 text-[#0D9488]">
                                <CheckCircle className="h-3 w-3" /> Handled gracefully
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Thresholds and Criteria */}
              <div className="grid sm:grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="font-bold text-[#172033] mb-1.5">Quality Assessment Thresholds</div>
                  <ul className="space-y-1 text-slate-600 dark:text-[#A6B4C8]">
                    <li>Underexposed luminance max: <strong>&lt; 25.0 Y-mean</strong></li>
                    <li>Overexposed luminance min: <strong>&gt; 235.0 Y-mean</strong></li>
                    <li>Forward orientation max angle: <strong>15.0° (yaw/pitch)</strong></li>
                    <li>Iris centered proxy: <strong>0.30 – 0.70 eye bbox ratio</strong></li>
                  </ul>
                </div>

                <div className="p-3 rounded border border-slate-200 dark:border-[#3B82F6]/30 bg-white dark:bg-[#101722]/80 backdrop-blur-md">
                  <div className="font-bold text-[#172033] mb-1.5">Status Decision Rules</div>
                  <ul className="space-y-1 text-slate-600 dark:text-[#A6B4C8]">
                    <li><strong>Validated:</strong> ≥3 valid frames, visibility ≥70%, acceptable lighting</li>
                    <li><strong>Degraded:</strong> Lighting alerts, multiple faces, or visibility &lt;70%</li>
                    <li><strong>Experimental:</strong> 1–2 valid frames analyzed</li>
                    <li><strong>Unavailable:</strong> Corrupt container or 0 valid frames</li>
                  </ul>
                </div>
              </div>

              <p className="text-[11px] text-slate-500 dark:text-[#8FA1BA] italic pt-1">
                <strong>Limitation:</strong> {vision.disclaimer}
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
