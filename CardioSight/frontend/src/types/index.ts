export type UserRole = 'super_admin' | 'doctor' | 'patient';

export interface User {
  id: number;
  full_name: string;
  email: string;
  role: UserRole;
  phone?: string;
  created_at: string;
  doctor_profile?: DoctorProfile;
  patient_profile?: PatientProfile;
}

export interface DoctorProfile {
  id: number;
  specialization: string;
  medical_registration_number?: string;
  experience_years?: number;
  working_days?: string;
  profile_description?: string;
  hospital_id: number;
}

export interface PatientProfile {
  id: number;
  age?: number;
  gender?: string;
}

export interface Hospital {
  id: number;
  name: string;
  address?: string;
  city?: string;
  description?: string;
}

export interface Doctor {
  id: number;
  full_name: string;
  specialization: string;
  experience_years?: number;
  working_days?: string;
  profile_description?: string;
  hospital_name: string;
  hospital_id: number;
}

export type AppointmentStatus = 'pending' | 'confirmed' | 'rejected' | 'cancelled' | 'completed';

export interface Appointment {
  id: number;
  patient_id: number;
  doctor_id: number;
  hospital_id: number;
  appointment_date: string;
  appointment_time: string;
  status: AppointmentStatus;
  reason?: string;
  consultation_notes?: string;
  created_at: string;
  patient_name?: string;
  doctor_name?: string;
  doctor_specialization?: string;
  hospital_name?: string;
  has_prescription?: boolean;
}

export const SUPPORTED_PRESCRIPTION_DRUGS = [
  'Amiodarone',
  'Amlodipine',
  'Apixaban',
  'Aspirin',
  'Atorvastatin',
  'Clopidogrel',
  'Dabigatran',
  'Digoxin',
  'Lisinopril',
  'Rivaroxaban',
  'Rosuvastatin',
  'Sacubitril-Valsartan',
  'Simvastatin',
  'Spironolactone',
  'Warfarin',
] as const;

export interface PrescriptionMedicationDraft {
  drug_name: string;
  dose: string;
  frequency: string;
  duration: string;
  instructions: string;
}

export interface PrescriptionPatientContextDraft {
  age: string;
  known_allergies: string;
  current_medicines: string;
  medical_conditions: string;
}

export interface TimeSlot {
  time: string;
  available: boolean;
}

export interface DashboardStats {
  total_appointments: number;
  today_appointments: number;
  pending_appointments: number;
  confirmed_appointments: number;
  completed_appointments: number;
  upcoming_appointments: number;
}

export interface ECGConditionResult {
  condition: string;
  abbreviation: string;
  probability: number;
  threshold: number;
  positive: boolean;
}

export interface ECGAnalysis {
  id: number;
  doctor_id: number;
  patient_reference?: string;
  file_name?: string;
  file_size?: number;
  prob_1davb: number;
  prob_rbbb: number;
  prob_lbbb: number;
  prob_af: number;
  prob_st: number;
  threshold: number;
  model_version: string;
  inference_duration_ms: number;
  created_at: string;
  doctor_name?: string;
}

export interface ECGAnalysisResult {
  analysis_id: number;
  conditions: ECGConditionResult[];
  model_version: string;
  inference_duration_ms: number;
  ecg_data: number[][];
}

export type InferenceModelKey = 'ecg' | 'chexnet' | 'pulse' | 'ai-cac' | 'echonet';
export type InferenceStatus = 'queued' | 'running' | 'completed' | 'failed';

export interface InferenceOutput {
  label: string;
  value: number;
  unit: string;
}

export interface InferenceArtifact {
  path: string;
  label: string;
  media_type: string;
  url: string;
}

export interface InferenceResult {
  summary: string;
  outputs: InferenceOutput[];
  labels: Array<string | { value: number; label: string }>;
  artifacts: InferenceArtifact[];
}

export interface InferenceJob {
  id: string;
  model_key: InferenceModelKey;
  status: InferenceStatus;
  patient_reference?: string | null;
  input_name: string;
  result?: InferenceResult | null;
  artifacts: InferenceArtifact[];
  error_message?: string | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface CardioGuideCitation {
  evidence_id: string;
  citation: string;
}

export interface CardioGuideEvidence {
  evidence_id: string;
  citation: string;
  text: string;
  source_url?: string | null;
  source_document_name?: string | null;
  source_section?: string | null;
  page_numbers?: Array<string | number> | null;
}

export interface CardioGuideAnswer {
  question: string;
  answer: string;
  claims: Array<{
    text: string;
    evidence_ids: string[];
    type: 'direct' | 'interpretation' | 'uncertain';
    citations: CardioGuideCitation[];
  }>;
  evidence_references: CardioGuideEvidence[];
  safety_flags: Array<{ code: string; severity: string; message: string }>;
  insufficient_evidence: boolean;
  answer_mode: string;
  clinical_validation: false;
  llm: { status?: string; provider?: string | null; model?: string | null };
}

export interface CardioGuideError {
  detail?: string;
  error?: { code: string; message: string };
  fallback_result?: CardioGuideAnswer | null;
}

export interface AuthContextType {
  user: User | null;
  token: string | null;
  login: (email: string, password: string) => Promise<User>;
  logout: () => void;
  isAuthenticated: boolean;
  isSuperAdmin: boolean;
  isDoctor: boolean;
  isPatient: boolean;
}

export interface AdminHospital {
  id: number;
  name: string;
  address?: string;
  city?: string;
}

export interface AdminDoctor {
  user_id: number;
  full_name: string;
  email: string;
  phone?: string;
  specialization: string;
  medical_registration_number?: string;
  experience_years?: number;
  hospital_id: number;
  is_active: boolean;
  setup_pending: boolean;
  created_at: string;
}

export interface AdminPatientRecord {
  id: number;
  hospital_id: number;
  record_number: string;
  full_name: string;
  contact_email?: string;
  contact_phone?: string;
  age?: number;
  gender?: string;
  linked_to_account: boolean;
  registration_code_expires_at?: string;
  created_at: string;
}

export interface IssuedPatientRecord extends AdminPatientRecord {
  registration_code: string;
}

export interface ProvisionedDoctor extends AdminDoctor {
  setup_url: string;
  setup_expires_at: string;
}
