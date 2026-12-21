import React, { useEffect, useState } from 'react';
import { AlertCircle, ChevronDown, ChevronUp, Clock3, FileText } from 'lucide-react';
import { isAxiosError } from 'axios';
import { Card } from '../../components/ui/Card';
import AuthenticatedArtifact from '../../components/Inference/AuthenticatedArtifact';
import api from '../../lib/api';
import { InferenceJob, InferenceModelKey } from '../../types';

const MODEL_TITLES: Record<InferenceModelKey, string> = {
  ecg: 'ECG',
  chexnet: 'Chest X-ray',
  pulse: 'Cardiac MRI',
  'ai-cac': 'CT Calcium',
  echonet: 'Echocardiogram',
};

function getErrorMessage(error: unknown): string {
  if (isAxiosError(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    return error.message || 'Could not load analysis history.';
  }
  return error instanceof Error ? error.message : 'Could not load analysis history.';
}

function formatOutput(job: InferenceJob, value: number, unit: string): string {
  if (unit === 'score' && (job.model_key === 'ecg' || job.model_key === 'chexnet')) {
    const percentage = value * 100;
    return percentage > 0 && percentage < 0.1
      ? '<0.1%'
      : `${percentage.toFixed(1)}%`;
  }
  return unit ? `${value} ${unit}` : String(value);
}

const InferenceHistory: React.FC = () => {
  const [jobs, setJobs] = useState<InferenceJob[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [expandedJobId, setExpandedJobId] = useState<string | null>(null);

  useEffect(() => {
    api.get<InferenceJob[]>('/inference/jobs')
      .then((response) => setJobs(response.data))
      .catch((requestError: unknown) => setError(getErrorMessage(requestError)))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-4 md:p-8">
      <header>
        <p className="mb-2 text-sm font-semibold uppercase tracking-wide text-primary-700">
          CardioSight AI workspace
        </p>
        <h1 className="flex items-center gap-3 text-2xl font-bold text-gray-900 md:text-3xl">
          <FileText className="text-primary-700" aria-hidden="true" />
          Model results history
        </h1>
        <p className="mt-2 text-gray-600">Previous analyses submitted from your doctor account.</p>
      </header>

      {loading && <Card><p className="text-gray-600">Loading history…</p></Card>}
      {error && (
        <div role="alert" className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <AlertCircle size={18} />
          {error}
        </div>
      )}
      {!loading && !error && jobs.length === 0 && (
        <Card>
          <div className="py-8 text-center">
            <Clock3 size={42} className="mx-auto mb-3 text-gray-400" />
            <p className="font-medium text-gray-800">No model jobs yet</p>
            <p className="mt-1 text-sm text-gray-500">Completed and in-progress analyses will appear here.</p>
          </div>
        </Card>
      )}

      <div className="space-y-4">
        {jobs.map((job) => {
          const expanded = expandedJobId === job.id;
          const stateStyle = job.status === 'completed'
            ? 'bg-green-50 text-green-800'
            : job.status === 'failed'
              ? 'bg-red-50 text-red-800'
              : 'bg-amber-50 text-amber-800';
          return (
            <Card key={job.id} className="p-0">
              <button
                type="button"
                onClick={() => setExpandedJobId(expanded ? null : job.id)}
                className="flex w-full flex-wrap items-center justify-between gap-4 p-5 text-left"
                aria-expanded={expanded}
              >
                <span>
                  <span className="block font-semibold text-gray-900">{MODEL_TITLES[job.model_key]}</span>
                  <span className="mt-1 block text-sm text-gray-500">
                    {new Date(job.created_at).toLocaleString()}
                    {job.patient_reference ? ` · Ref: ${job.patient_reference}` : ''}
                  </span>
                </span>
                <span className="flex items-center gap-3">
                  <span className={`rounded-full px-3 py-1 text-xs font-semibold capitalize ${stateStyle}`}>
                    {job.status}
                  </span>
                  {expanded ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
                </span>
              </button>

              {expanded && (
                <div className="space-y-4 border-t border-gray-200 p-5">
                  {job.result?.summary && (
                    <p className="text-sm leading-6 text-gray-700">{job.result.summary}</p>
                  )}
                  {job.error_message && (
                    <p role="alert" className="whitespace-pre-wrap text-sm text-red-700">{job.error_message}</p>
                  )}
                  {job.result?.outputs && job.result.outputs.length > 0 && (
                    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                      {job.result.outputs.map((output) => (
                        <div key={output.label} className="rounded-lg bg-gray-50 p-3">
                          <p className="text-xs text-gray-500">{output.label}</p>
                          <p className="mt-1 font-semibold text-gray-900">
                            {formatOutput(job, output.value, output.unit)}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                  {job.artifacts.length > 0 && (
                    <div className="grid gap-4 lg:grid-cols-2">
                      {job.artifacts.map((artifact) => (
                        <AuthenticatedArtifact key={artifact.path} artifact={artifact} />
                      ))}
                    </div>
                  )}
                </div>
              )}
            </Card>
          );
        })}
      </div>
    </div>
  );
};

export default InferenceHistory;
