
export enum View {
  LANDING = 'LANDING',
  FEATURES = 'FEATURES',
  DASHBOARD = 'DASHBOARD'
}

export interface UPSCParameter {
  score: number;
  explanation: string;
  transcript_evidence: string[];
  visual_evidence: string[];
}

export interface UPSCScoringReport {
  mental_alertness: UPSCParameter;
  critical_power_of_assimilation: UPSCParameter;
  clear_and_logical_exposition: UPSCParameter;
  balance_of_judgment: UPSCParameter;
  variety_and_depth_of_interest: UPSCParameter;
  social_cohesion_and_leadership: UPSCParameter;
  intellectual_integrity: UPSCParameter;
  moral_integrity: UPSCParameter;
  overall_summary?: string;
}

export interface TimeSlice {
  segment_id: string;
  start_ms: number;
  end_ms: number;
  time_range: string;
  transcript: string;
  visual_behavior: Record<string, string>;
  upsc_scores?: UPSCScoringReport;
  evidence: string[];
  insight?: string;
  score: number;
}

export interface Candidate {
  id: string;
  name: string;
  role: string;
  status: 'active' | 'completed' | 'scheduled' | 'processing' | 'failed';
  timeAgo?: string;
  avatar: string;
  integrityScore?: number;
  confidenceScore?: number;
  riskScore?: number;
  executiveSummary?: string;
  chatHistory?: Message[];
  slices?: TimeSlice[];
  upscScores?: UPSCScoringReport;
  upscAverages?: Record<string, number>;
  qaPairs?: QuestionAnswerPair[];
  logs?: string[];
}

export interface QuestionAnswerPair {
  qa_index: number;
  question_text: string;
  response_text: string;
  question_start_ms: number;
  question_end_ms: number;
  response_start_ms: number;
  response_end_ms: number;
  analysis?: {
    summary: string;
    confidence_indicators: string;
    communication_clarity: string;
  };
}

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: string;
  isThinking?: boolean;
}

export interface AnalysisStatus {
  status: 'created' | 'processing' | 'completed' | 'failed';
  progress: number;
  currentStep: string;
  errorMessage?: string;
  slices?: TimeSlice[];
  logs?: string[];
}
