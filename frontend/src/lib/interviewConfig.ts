export type InterviewerMode = 'ai_interviewer' | 'self_paced';
export type InterviewerPersonality = 'professional' | 'friendly' | 'challenging' | 'technical';
export type InterviewCategory = 'Behavioral' | 'Technical' | 'Mixed';

export const INTERVIEWER_PERSONALITIES: Array<{
  value: InterviewerPersonality;
  label: string;
  interviewer: string;
  desc: string;
}> = [
  {
    value: 'professional',
    label: 'Professional',
    interviewer: 'Morgan · Principal Interviewer',
    desc: 'Formal, balanced, and structured.',
  },
  {
    value: 'friendly',
    label: 'Friendly',
    interviewer: 'Alex · Talent Partner',
    desc: 'Supportive, warm, and conversational.',
  },
  {
    value: 'challenging',
    label: 'Challenging',
    interviewer: 'Jordan · Bar Raiser',
    desc: 'Probes deeper into trade-offs and impact.',
  },
  {
    value: 'technical',
    label: 'Technical',
    interviewer: 'Dr. Patel · Staff Architect',
    desc: 'Focuses on technical reasoning and depth.',
  },
];

export const INTERVIEW_TYPES: Array<{
  value: InterviewCategory;
  title: string;
  desc: string;
}> = [
  {
    value: 'Behavioral',
    title: 'Behavioral',
    desc: 'Past project ownership, collaboration, and STAR-structured scenarios.',
  },
  {
    value: 'Technical',
    title: 'Technical',
    desc: 'System design, trade-off reasoning, and core domain implementation.',
  },
  {
    value: 'Mixed',
    title: 'Mixed',
    desc: 'Balanced blend of technical problem-solving and behavioral prompts.',
  },
];

export const EXPERIENCE_LEVELS = [
  { value: 'Entry-level (0-2 years)', label: 'Entry-level', sub: '0–2 years' },
  { value: 'Mid-level (3-5 years)', label: 'Mid-level', sub: '3–5 years' },
  { value: 'Senior / Lead (5+ years)', label: 'Senior / Lead', sub: '5+ years' },
];

export const DIFFICULTY_LEVELS = [
  { value: 'Easy (Beginner)', label: 'Foundational', sub: 'Core concepts' },
  { value: 'Medium (Intermediate)', label: 'Standard', sub: 'Role-ready depth' },
  { value: 'Hard (Advanced)', label: 'Challenging', sub: 'Deep trade-offs' },
];

export const SPEECH_LANGUAGES = [
  { value: 'en-US', label: 'English (United States)' },
  { value: 'en-GB', label: 'English (United Kingdom)' },
  { value: 'en-IN', label: 'English (India)' },
  { value: 'en-AU', label: 'English (Australia)' },
  { value: 'en-CA', label: 'English (Canada)' },
];

