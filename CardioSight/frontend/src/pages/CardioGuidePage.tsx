import React, { FormEvent, useEffect, useState } from 'react';
import { AlertCircle, Bot, Download, Loader2, RefreshCw, Send, ShieldAlert } from 'lucide-react';
import { isAxiosError } from 'axios';
import { Card } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import api from '../lib/api';
import { Appointment, CardioGuideAnswer, CardioGuideError } from '../types';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  answer?: CardioGuideAnswer;
  warning?: string;
}

function messageFromError(error: unknown): string {
  if (isAxiosError<CardioGuideError>(error)) {
    const body = error.response?.data;
    return body?.error?.message || body?.detail || error.message || 'CardioGuide could not answer this question.';
  }
  return error instanceof Error ? error.message : 'CardioGuide could not answer this question.';
}

function safeSourceUrl(value?: string | null): string | undefined {
  if (!value) return undefined;
  try {
    const url = new URL(value);
    return url.protocol === 'https:' || url.protocol === 'http:' ? url.toString() : undefined;
  } catch {
    return undefined;
  }
}

const CardioGuidePage: React.FC = () => {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState<'checking' | 'ready' | 'unavailable'>('checking');
  const [prescriptions, setPrescriptions] = useState<Appointment[]>([]);
  const [prescriptionsLoading, setPrescriptionsLoading] = useState(true);
  const [prescriptionsError, setPrescriptionsError] = useState('');
  const [downloadingAppointmentId, setDownloadingAppointmentId] = useState<number | null>(null);
  const [downloadError, setDownloadError] = useState('');

  useEffect(() => {
    let active = true;
    api.get('/cardioguide/health')
      .then(() => {
        if (active) setHealth('ready');
      })
      .catch(() => {
        if (active) setHealth('unavailable');
      });
    return () => {
      active = false;
    };
  }, []);

  const fetchPrescriptions = async () => {
    setPrescriptionsError('');
    setPrescriptionsLoading(true);
    try {
      const response = await api.get<Appointment[]>('/appointments/my');
      setPrescriptions(response.data);
    } catch (error) {
      console.error('Failed to load prescriptions', error);
      setPrescriptionsError('Could not load prescription guides. Please refresh and try again.');
    } finally {
      setPrescriptionsLoading(false);
    }
  };

  useEffect(() => {
    void fetchPrescriptions();
  }, []);

  const downloadSafetyInstructions = async (appointmentId: number) => {
    if (downloadingAppointmentId !== null) return;
    setDownloadError('');
    setDownloadingAppointmentId(appointmentId);
    try {
      const response = await api.get(
        `/appointments/${appointmentId}/safety-instructions.pdf`,
        { responseType: 'blob' },
      );
      const url = URL.createObjectURL(response.data);
      const link = document.createElement('a');
      link.href = url;
      link.download = `cardioguide-safety-${appointmentId}.pdf`;
      link.style.display = 'none';
      document.body.appendChild(link);
      try {
        link.click();
      } finally {
        link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      }
    } catch (error) {
      console.error('Failed to download CardioGuide safety instructions', error);
      setDownloadError(
        isAxiosError(error)
          ? `Could not download the safety PDF: ${error.message}`
          : 'Could not download the safety PDF. Please try again later.',
      );
    } finally {
      setDownloadingAppointmentId(null);
    }
  };

  const submitQuestion = async (event: FormEvent) => {
    event.preventDefault();
    const submittedQuestion = question.trim();
    if (!submittedQuestion || loading) return;

    const userMessage: ChatMessage = {
      id: `${Date.now()}-user`,
      role: 'user',
      text: submittedQuestion,
    };
    setMessages((current) => [...current, userMessage]);
    setQuestion('');
    setLoading(true);

    try {
      const response = await api.post<CardioGuideAnswer>('/cardioguide/ask', {
        question: submittedQuestion,
      });
      setMessages((current) => [
        ...current,
        {
          id: `${Date.now()}-assistant`,
          role: 'assistant',
          text: response.data.answer,
          answer: response.data,
        },
      ]);
      setHealth('ready');
    } catch (error) {
      const body = isAxiosError<CardioGuideError>(error) ? error.response?.data : undefined;
      const fallbackResult = body?.fallback_result;
      if (fallbackResult) {
        setMessages((current) => [
          ...current,
          {
            id: `${Date.now()}-fallback`,
            role: 'assistant',
            text: fallbackResult.answer,
            answer: fallbackResult,
            warning: body.error?.message || 'The configured answer provider failed; showing the grounded retrieval-only result.',
          },
        ]);
        setHealth('ready');
      } else {
        setMessages((current) => [
          ...current,
          {
            id: `${Date.now()}-error`,
            role: 'assistant',
            text: messageFromError(error),
            warning: 'The answer service did not complete this request.',
          },
        ]);
        setHealth('unavailable');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="mx-auto flex min-h-full max-w-5xl flex-col gap-6 p-4 md:p-8">
      <header>
        <p className="mb-2 text-sm font-semibold uppercase tracking-wide text-primary-700">
          CardioSight education
        </p>
        <h1 className="flex items-center gap-3 text-2xl font-bold text-gray-900 md:text-3xl">
          <Bot className="text-primary-700" aria-hidden="true" />
          CardioGuide
        </h1>
        <p className="mt-2 max-w-3xl text-gray-600">
          Ask general cardiac nutrition, lifestyle, or medication-information questions. Answers reuse the existing evidence retrieval, citations, and safety rules.
        </p>
      </header>

      <div className="rounded-lg border border-amber-200 bg-amber-50 p-4 text-sm leading-6 text-amber-900">
        <div className="flex items-start gap-2">
          <ShieldAlert className="mt-0.5 shrink-0" size={18} aria-hidden="true" />
          <p>
            <strong>Educational information only.</strong> CardioGuide is not a diagnostic tool or substitute for a clinician. Do not enter names, record numbers, or other identifying health information. Seek urgent care for emergency symptoms.
          </p>
        </div>
      </div>

      <Card>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-gray-900">Prescription safety guides</h2>
            <p className="mt-1 text-sm text-gray-600">
              After your doctor completes a prescription, refresh this list and download its label-based safety PDF.
            </p>
          </div>
          <Button
            type="button"
            variant="secondary"
            onClick={() => void fetchPrescriptions()}
            disabled={prescriptionsLoading}
          >
            <RefreshCw className={`mr-2 inline ${prescriptionsLoading ? 'animate-spin' : ''}`} size={16} />
            Refresh guides
          </Button>
        </div>
        <div className="mt-4 space-y-3">
          {downloadError && (
            <p className="rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
              {downloadError}
            </p>
          )}
          {prescriptionsError ? (
            <p className="rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
              {prescriptionsError}
            </p>
          ) : prescriptionsLoading ? (
            <p className="rounded-lg bg-gray-50 p-4 text-sm text-gray-600" role="status">
              Loading prescription guides…
            </p>
          ) : prescriptions.filter((appointment) => appointment.has_prescription).length === 0 ? (
            <p className="rounded-lg bg-gray-50 p-4 text-sm text-gray-600">
              No prescriptions are available yet. The PDF will appear here after your doctor submits one.
            </p>
          ) : (
            prescriptions
              .filter((appointment) => appointment.has_prescription)
              .map((appointment) => (
                <div
                  key={appointment.id}
                  className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-gray-200 p-4"
                >
                  <div>
                    <p className="font-medium text-gray-900">{appointment.doctor_name}</p>
                    <p className="text-sm text-gray-600">
                      {appointment.doctor_specialization} · {appointment.appointment_date}
                    </p>
                  </div>
                  <Button
                    onClick={() => void downloadSafetyInstructions(appointment.id)}
                    disabled={downloadingAppointmentId !== null}
                  >
                    {downloadingAppointmentId === appointment.id
                      ? <Loader2 className="mr-2 inline animate-spin" size={17} />
                      : <Download className="mr-2 inline" size={17} />}
                    {downloadingAppointmentId === appointment.id ? 'Preparing PDF…' : 'Download safety PDF'}
                  </Button>
                </div>
              ))
          )}
        </div>
      </Card>

      <Card className="flex flex-1 flex-col">
        <div className="mb-4 flex items-center justify-between gap-3 border-b border-gray-100 pb-3">
          <h2 className="font-semibold text-gray-900">Evidence-grounded chat</h2>
          <span className={`rounded-full px-3 py-1 text-xs font-semibold ${
            health === 'ready'
              ? 'bg-green-50 text-green-800'
              : health === 'checking'
                ? 'bg-amber-50 text-amber-800'
                : 'bg-gray-100 text-gray-700'
          }`}>
            {health === 'ready' ? 'Connected' : health === 'checking' ? 'Checking service' : 'Service unavailable'}
          </span>
        </div>

        <div className="mb-5 flex-1 space-y-4">
          {messages.length === 0 && (
            <div className="rounded-lg bg-gray-50 p-5 text-sm text-gray-600">
              <p className="font-medium text-gray-800">Start with a general question</p>
              <p className="mt-1">For example: “What are common ways to reduce sodium in meals?”</p>
            </div>
          )}
          {messages.map((message) => (
            <article
              key={message.id}
              className={`rounded-xl p-4 ${
                message.role === 'user'
                  ? 'ml-6 bg-primary-50 text-gray-900 md:ml-16'
                  : 'mr-6 border border-gray-200 bg-white text-gray-800 md:mr-16'
              }`}
            >
              <p className="whitespace-pre-wrap leading-7">{message.text}</p>
              {message.warning && (
                <p className="mt-3 flex items-start gap-2 rounded-md bg-amber-50 p-3 text-sm text-amber-900">
                  <AlertCircle size={17} className="mt-0.5 shrink-0" />
                  {message.warning}
                </p>
              )}
              {message.answer?.safety_flags.map((flag) => (
                <p key={flag.code} className="mt-3 flex items-start gap-2 rounded-md bg-red-50 p-3 text-sm text-red-900">
                  <ShieldAlert size={17} className="mt-0.5 shrink-0" />
                  <span><strong>{flag.severity}:</strong> {flag.message}</span>
                </p>
              ))}
              {message.answer?.claims && message.answer.claims.length > 0 && (
                <div className="mt-4 space-y-2 border-t border-gray-100 pt-3">
                  <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">Grounded claims</h3>
                  {message.answer.claims.map((claim, index) => (
                    <p key={`${claim.type}-${index}`} className="text-sm leading-6 text-gray-700">
                      {claim.text}
                    </p>
                  ))}
                </div>
              )}
              {message.answer?.evidence_references && message.answer.evidence_references.length > 0 && (
                <details className="mt-4 border-t border-gray-100 pt-3">
                  <summary className="cursor-pointer text-sm font-semibold text-primary-800">
                    Sources ({message.answer.evidence_references.length})
                  </summary>
                  <ul className="mt-3 space-y-3">
                    {message.answer.evidence_references.map((evidence) => {
                      const sourceUrl = safeSourceUrl(evidence.source_url);
                      return (
                        <li key={evidence.evidence_id} className="rounded-md bg-gray-50 p-3 text-sm">
                          <p className="font-medium text-gray-800">{evidence.citation}</p>
                          {(evidence.source_section || evidence.page_numbers?.length) && (
                            <p className="mt-1 text-xs text-gray-500">
                              {[evidence.source_section, evidence.page_numbers?.length
                                ? `Pages ${evidence.page_numbers.join(', ')}`
                                : null].filter(Boolean).join(' · ')}
                            </p>
                          )}
                          <p className="mt-2 line-clamp-4 leading-6 text-gray-600">{evidence.text}</p>
                          {sourceUrl && (
                            <a
                              className="mt-2 inline-block text-xs font-medium text-primary-700 underline"
                              href={sourceUrl}
                              target="_blank"
                              rel="noreferrer"
                            >
                              Open source
                            </a>
                          )}
                        </li>
                      );
                    })}
                  </ul>
                </details>
              )}
              {message.answer?.insufficient_evidence && (
                <p className="mt-3 text-xs text-gray-500">The retrieved sources may not contain enough information to answer fully.</p>
              )}
            </article>
          ))}
          {loading && (
            <div className="flex items-center gap-2 text-sm text-gray-600" role="status">
              <Loader2 className="animate-spin text-primary-700" size={18} />
              Retrieving and checking evidence…
            </div>
          )}
        </div>

        <form onSubmit={submitQuestion} className="border-t border-gray-100 pt-4">
          <label htmlFor="guide-question" className="mb-2 block text-sm font-medium text-gray-700">
            Your question
          </label>
          <textarea
            id="guide-question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            maxLength={2000}
            rows={3}
            placeholder="Ask a general cardiac education question…"
            className="input resize-y"
            disabled={loading}
          />
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs text-gray-500">{question.length}/2000 characters</span>
            <Button type="submit" disabled={loading || !question.trim()}>
              {loading ? <Loader2 className="mr-2 inline animate-spin" size={17} /> : <Send className="mr-2 inline" size={17} />}
              Send question
            </Button>
          </div>
        </form>
      </Card>
    </div>
  );
};

export default CardioGuidePage;
