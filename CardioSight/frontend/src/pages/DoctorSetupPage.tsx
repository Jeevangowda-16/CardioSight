import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, AlertCircle, ShieldCheck } from 'lucide-react';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import api from '../lib/api';

const readSetupToken = (): string => {
  const token = new URLSearchParams(window.location.hash.slice(1)).get('token') || '';
  if (token) {
    window.history.replaceState(
      null,
      document.title,
      `${window.location.pathname}${window.location.search}`,
    );
  }
  return token;
};

const DoctorSetupPage: React.FC = () => {
  const [setupToken] = useState(readSetupToken);
  const [password, setPassword] = useState('');
  const [confirmation, setConfirmation] = useState('');
  const [error, setError] = useState('');
  const [complete, setComplete] = useState(false);
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError('');
    if (!setupToken) {
      setError('This setup link is missing or invalid. Ask the hospital administrator for a new one.');
      return;
    }
    if (password !== confirmation) {
      setError('The passwords do not match.');
      return;
    }

    setLoading(true);
    try {
      await api.post('/auth/doctor/setup', {
        setup_token: setupToken,
        new_password: password,
      });
      setComplete(true);
      setPassword('');
      setConfirmation('');
    } catch (requestError: unknown) {
      const detail = (
        requestError as { response?: { data?: { detail?: string } } }
      ).response?.data?.detail;
      setError(detail || 'Password setup failed. The link may have expired or been used.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-primary-50 to-teal-50 flex items-center justify-center p-4">
      <div className="w-full max-w-lg">
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-2 mb-2">
            <Activity className="text-primary-600" size={40} />
            <h1 className="text-4xl font-bold text-gray-900">CardioSight</h1>
          </div>
          <p className="text-gray-600">Secure doctor account setup</p>
        </div>

        <div className="rounded-xl bg-white p-8 shadow-lg">
          <div className="mb-6 flex items-start gap-3 rounded-lg border border-blue-100 bg-blue-50 p-4">
            <ShieldCheck className="mt-0.5 text-blue-700" size={20} />
            <p className="text-sm text-blue-900">
              Choose a private password. The hospital setup link can be used once
              and expires after 24 hours.
            </p>
          </div>

          {error && (
            <div role="alert" className="mb-4 flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-red-800">
              <AlertCircle size={20} className="mt-0.5 flex-shrink-0" />
              <span className="text-sm">{error}</span>
            </div>
          )}

          {complete ? (
            <div role="status" className="text-center">
              <h2 className="text-lg font-semibold text-slate-900">Password set</h2>
              <p className="mt-2 text-sm text-slate-600">You can now sign in to the doctor portal.</p>
              <Link to="/login" className="mt-5 inline-block text-primary-700 hover:text-primary-800 font-medium">
                Continue to sign in
              </Link>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-4">
              <Input
                label="New password (12-72 characters)"
                type="password"
                autoComplete="new-password"
                minLength={12}
                maxLength={72}
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                required
              />
              <Input
                label="Confirm password"
                type="password"
                autoComplete="new-password"
                minLength={12}
                maxLength={72}
                value={confirmation}
                onChange={(event) => setConfirmation(event.target.value)}
                required
              />
              <Button type="submit" className="w-full" disabled={loading || !setupToken}>
                {loading ? 'Setting password...' : 'Set password'}
              </Button>
              <p className="text-center text-xs text-slate-500">
                Passwords are hashed before storage. Do not share the setup link.
              </p>
            </form>
          )}
        </div>
      </div>
    </div>
  );
};

export default DoctorSetupPage;
