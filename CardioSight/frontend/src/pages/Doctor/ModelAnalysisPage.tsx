import React, { useEffect, useMemo, useState } from 'react';
import { AlertCircle, Activity, Loader2, Play, ShieldAlert } from 'lucide-react';
import { isAxiosError } from 'axios';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import AuthenticatedArtifact from '../../components/Inference/AuthenticatedArtifact';
import api from '../../lib/api';
import { InferenceJob, InferenceModelKey } from '../../types';

interface ModelPageConfig {
  title: string;
  description: string;
  accept: string;
  fileLabel: string;
  inputHint: string;
  disclaimer: string;
}

const MODEL_CONFIGS: Record<InferenceModelKey, ModelPageConfig> = {
  ecg: {
    title: 'ECG Analysis',
    description: 'Six-condition classification of a complete 12-lead ECG exam.',
    accept: '.csv,text/csv',
    fileLabel: 'Model-ready ECG CSV',
    inputHint: 'Headerless numeric CSV with exactly 4096 rows × 12 leads, already in the checkpoint channel order.',
    disclaimer: 'All six sigmoid scores are model outputs, not diagnoses. The existing ECG source materials disagree on limb-lead ordering; do not upload recordings until their channel order is verified.',
  },
  chexnet: {
    title: 'Chest X-ray Analysis',
    description: 'Fourteen-label CheXNet inference for one complete chest X-ray image.',
    accept: '.png,.jpg,.jpeg,.tif,.tiff,.bmp,image/*',
    fileLabel: 'Complete chest X-ray image',
    inputHint: 'One PNG, JPEG, TIFF, or BMP image. The original runner converts it to RGB and applies its verified ten-crop preprocessing.',
    disclaimer: 'The 14 independent scores are research outputs and are not a confirmed clinical diagnosis.',
  },
  pulse: {
    title: 'Cardiac MRI Analysis',
    description: 'Five-fold PULSE segmentation of a complete cardiac MRI volume.',
    accept: '.nii,.nii.gz,application/gzip',
    fileLabel: 'Complete short-axis MRI volume',
    inputHint: 'One complete NIfTI volume (.nii or .nii.gz). A single 2D slice is not accepted.',
    disclaimer: 'The mask labels are background, RV, myocardium, and LV. This segmentation is a model output and is not a diagnosis.',
  },
  'ai-cac': {
    title: 'CT Calcium Analysis',
    description: 'AI-CAC segmentation and score generation from a complete DICOM study.',
    accept: '.zip,application/zip',
    fileLabel: 'ZIP of one complete DICOM study',
    inputHint: 'ZIP the entire study/series folder. The server safely extracts it and applies the runner’s original series suitability rules; ambiguous or unsuitable series are rejected.',
    disclaimer: 'The predicted mask and Agatston-style score are research/testing outputs, not a confirmed clinical diagnosis. A contrast-ambiguous or unsuitable series will not be inferred.',
  },
  echonet: {
    title: 'Echocardiogram Analysis',
    description: 'EF regression and LV segmentation using a complete echocardiogram video.',
    accept: '.avi,video/x-msvideo',
    fileLabel: 'Complete 112 × 112 AVI video',
    inputHint: 'One complete AVI video in the verified 112 × 112 format. The existing demo TRAIN videos provide the normalization statistics required by the runner.',
    disclaimer: 'EF estimates and LV masks are model outputs for research/testing, not a confirmed clinical diagnosis.',
  },
};

function errorMessage(error: unknown): string {
  if (isAxiosError<{ detail?: unknown }>(error)) {
    const detail = error.response?.data?.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item: unknown) => {
          if (
            typeof item === 'object'
            && item !== null
            && 'msg' in item
            && typeof item.msg === 'string'
          ) {
            const location = 'loc' in item && Array.isArray(item.loc)
              ? item.loc.filter((part): part is string => typeof part === 'string').join('.')
              : '';
            return location ? `${location}: ${item.msg}` : item.msg;
          }
          return null;
        })
        .filter((message): message is string => message !== null);
      if (messages.length) return messages.join(' ');
    }
    return error.message || 'The request could not be completed.';
  }
  return error instanceof Error ? error.message : 'The request could not be completed.';
}

const ModelAnalysisPage: React.FC<{ modelKey: InferenceModelKey }> = ({ modelKey }) => {
  const config = MODEL_CONFIGS[modelKey];
  const [file, setFile] = useState<File | null>(null);
  const [patientReference, setPatientReference] = useState('');
  const [job, setJob] = useState<InferenceJob | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');
  const [pollError, setPollError] = useState('');
  const previewUrl = useMemo(
    () => (file && (file.type.startsWith('image/') || file.type.startsWith('video/'))
      ? URL.createObjectURL(file)
      : ''),
    [file],
  );

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  useEffect(() => {
    if (!job?.id || job.status === 'completed' || job.status === 'failed') return undefined;
    let active = true;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const response = await api.get<InferenceJob>(`/inference/jobs/${job.id}`);
        if (!active) return;
        setJob(response.data);
        setPollError('');
        if (response.data.status === 'queued' || response.data.status === 'running') {
          timer = window.setTimeout(poll, 1800);
        }
      } catch (pollingError) {
        if (active) {
          setPollError(errorMessage(pollingError));
          timer = window.setTimeout(poll, 3000);
        }
      }
    };

    timer = window.setTimeout(poll, 1200);
    return () => {
      active = false;
      if (timer !== undefined) window.clearTimeout(timer);
    };
  }, [job?.id, job?.status]);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!file) {
      setError('Choose an input file before starting inference.');
      return;
    }

    setSubmitting(true);
    setError('');
    setPollError('');
    setJob(null);
    const formData = new FormData();
    formData.append('file', file);
    if (patientReference.trim()) formData.append('patient_reference', patientReference.trim());

    try {
      const response = await api.post<InferenceJob>(
        `/inference/${modelKey}`,
        formData,
      );
      setJob(response.data);
    } catch (requestError) {
      setError(errorMessage(requestError));
    } finally {
      setSubmitting(false);
    }
  };

  const outputValue = (value: number, unit: string) => {
    if (unit === 'score' && (modelKey === 'ecg' || modelKey === 'chexnet')) {
      const percentage = value * 100;
      return percentage > 0 && percentage < 0.1
        ? '<0.1%'
        : `${percentage.toFixed(1)}%`;
    }
    return unit ? `${value} ${unit}` : String(value);
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6 p-4 md:p-8">
      <header className="mb-2">
        <p className="mb-2 text-sm font-semibold uppercase tracking-wide text-primary-700">
          CardioSight AI workspace
        </p>
        <h1 className="flex items-center gap-3 text-2xl font-bold text-gray-900 md:text-3xl">
          <Activity className="text-primary-700" aria-hidden="true" />
          {config.title}
        </h1>
        <p className="mt-2 max-w-3xl text-gray-600">{config.description}</p>
      </header>

      <Card>
        <form className="space-y-5" onSubmit={submit}>
          <div>
            <label htmlFor="model-input" className="mb-2 block text-sm font-semibold text-gray-800">
              {config.fileLabel}
            </label>
            <input
              id="model-input"
              type="file"
              accept={config.accept}
              onChange={(event) => {
                setFile(event.target.files?.[0] || null);
                setError('');
                setJob(null);
              }}
              className="block w-full text-sm text-gray-600 file:mr-4 file:rounded-lg file:border-0 file:bg-primary-50 file:px-4 file:py-2.5 file:font-semibold file:text-primary-800 hover:file:bg-primary-100"
            />
            <p className="mt-2 text-sm leading-6 text-gray-500">{config.inputHint}</p>
            {file && <p className="mt-2 break-all text-sm text-gray-700">Selected: {file.name}</p>}
          </div>

          {previewUrl && file?.type.startsWith('image/') && (
            <div className="max-w-2xl rounded-lg border border-gray-200 bg-gray-50 p-3">
              <p className="mb-2 text-sm font-medium text-gray-700">Input preview</p>
              <img src={previewUrl} alt="Uploaded chest X-ray preview" className="max-h-96 w-full object-contain" />
            </div>
          )}
          {previewUrl && file?.type.startsWith('video/') && (
            <div className="max-w-2xl rounded-lg border border-gray-200 bg-gray-50 p-3">
              <p className="mb-2 text-sm font-medium text-gray-700">Input video preview</p>
              <video src={previewUrl} controls className="max-h-96 w-full rounded-md" />
            </div>
          )}

          <Input
            label="Patient reference (optional)"
            value={patientReference}
            onChange={(event) => setPatientReference(event.target.value)}
            maxLength={120}
            placeholder="Local reference for your history"
          />

          <div className="flex flex-wrap items-center gap-3">
            <Button type="submit" disabled={!file || submitting || (job?.status === 'queued' || job?.status === 'running')}>
              {submitting ? <Loader2 className="mr-2 inline animate-spin" size={18} /> : <Play className="mr-2 inline" size={18} />}
              {submitting ? 'Submitting…' : 'Run analysis'}
            </Button>
            <span className="text-sm text-gray-500">
              The job runs in its existing isolated model environment. Only one inference job runs at a time.
            </span>
          </div>
        </form>
      </Card>

      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm leading-6 text-amber-900">
        <div className="flex items-start gap-2">
          <ShieldAlert className="mt-0.5 shrink-0" size={18} aria-hidden="true" />
          <p><strong>Decision-support only.</strong> {config.disclaimer}</p>
        </div>
      </div>

      {error && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          <AlertCircle size={18} className="mt-0.5 shrink-0" />
          <p>{error}</p>
        </div>
      )}

      {job && (job.status === 'queued' || job.status === 'running') && (
        <Card>
          <div className="flex items-center gap-3">
            <Loader2 className="animate-spin text-primary-700" size={24} aria-hidden="true" />
            <div>
              <h2 className="font-semibold text-gray-900">
                {job.status === 'queued' ? 'Waiting for the inference worker' : 'Inference is running'}
              </h2>
              <p className="text-sm text-gray-600">Job {job.id}. This page checks status automatically.</p>
            </div>
          </div>
          {pollError && <p role="alert" className="mt-3 text-sm text-red-700">{pollError}</p>}
        </Card>
      )}

      {job?.status === 'failed' && (
        <div role="alert" className="rounded-lg border border-red-200 bg-red-50 p-4">
          <h2 className="font-semibold text-red-900">Inference failed</h2>
          <p className="mt-1 whitespace-pre-wrap text-sm text-red-800">
            {job.error_message || 'The runner did not complete successfully.'}
          </p>
        </div>
      )}

      {job?.status === 'completed' && job.result && (
        <section className="space-y-5" aria-labelledby="model-results-title">
          <Card>
            <div className="mb-5 flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 id="model-results-title" className="text-xl font-semibold text-gray-900">Model results</h2>
                <p className="mt-1 text-sm text-gray-600">{job.result.summary}</p>
              </div>
              <p className="text-xs text-gray-500">Job {job.id}</p>
            </div>

            {job.result.outputs.length > 0 && (
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {job.result.outputs.map((output) => (
                  <div key={output.label} className="rounded-lg border border-gray-200 bg-gray-50 p-4">
                    <p className="text-sm text-gray-600">{output.label}</p>
                    <p className="mt-1 break-words text-xl font-semibold text-gray-900">
                      {outputValue(output.value, output.unit)}
                    </p>
                  </div>
                ))}
              </div>
            )}

            {job.result.labels.length > 0 && (
              <div className="mt-5">
                <h3 className="mb-2 text-sm font-semibold text-gray-700">
                  {modelKey === 'pulse' || modelKey === 'echonet' || modelKey === 'ai-cac' ? 'Segmentation labels' : 'Output order'}
                </h3>
                <div className="flex flex-wrap gap-2">
                  {job.result.labels.map((label) => {
                    const text = typeof label === 'string' ? label : `${label.value}: ${label.label}`;
                    return (
                      <span key={text} className="rounded-full bg-primary-50 px-3 py-1 text-xs font-medium text-primary-800">
                        {text}
                      </span>
                    );
                  })}
                </div>
              </div>
            )}
          </Card>

          <div className="grid gap-4 lg:grid-cols-2">
            {job.artifacts.map((artifact) => (
              <AuthenticatedArtifact key={artifact.path} artifact={artifact} />
            ))}
          </div>
        </section>
      )}
    </div>
  );
};

export default ModelAnalysisPage;
