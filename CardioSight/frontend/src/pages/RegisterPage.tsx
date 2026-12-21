import React, { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, AlertCircle, ShieldCheck } from 'lucide-react';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { useAuth } from '../context/AuthContext';
import api from '../lib/api';

const RegisterPage: React.FC = () => {
  const [registrationCode, setRegistrationCode] = useState('');
  const [email, setEmail] = useState('');
  const [phone, setPhone] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const { login } = useAuth();
  const navigate = useNavigate();

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    setError('');
    setLoading(true);

    try {
      await api.post('/auth/register/patient', {
        registration_code: registrationCode.trim(),
        email,
        phone: phone || undefined,
        password,
      });
      const user = await login(email, password);
      navigate(user.role === 'patient' ? '/patient/dashboard' : '/login');
    } catch (requestError: unknown) {
      const detail = (
        requestError as { response?: { data?: { detail?: string } } }
      ).response?.data?.detail;
      setError(detail || 'Registration failed. Check your code and try again.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-primary-50 to-teal-50 flex items-center justify-center p-4">
      <div className="w-full max-w-xl">
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-2 mb-2">
            <Activity className="text-primary-600" size={40} />
            <h1 className="text-4xl font-bold text-gray-900">CardioSight</h1>
          </div>
          <p className="text-gray-600">Create your patient account</p>
        </div>

        <div className="bg-white rounded-lg shadow-lg p-8">
          <div className="flex items-start gap-3 rounded-lg bg-teal-50 border border-teal-100 p-4 mb-6">
            <ShieldCheck className="text-teal-700 mt-0.5" size={20} />
            <p className="text-sm text-teal-900">
              Patient accounts are linked to hospital records. Enter the unique,
              one-time registration code provided by the hospital.
            </p>
          </div>

          {error && (
            <div className="bg-red-50 border border-red-200 text-red-700 px-4 py-3 rounded-lg mb-4 flex items-start gap-2">
              <AlertCircle size={20} className="flex-shrink-0 mt-0.5" />
              <span className="text-sm">{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <Input
              label="Hospital registration code"
              value={registrationCode}
              onChange={(event) => setRegistrationCode(event.target.value)}
              autoComplete="one-time-code"
              required
            />
            <Input
              label="Email"
              type="email"
              value={email}
              onChange={(event) => setEmail(event.target.value)}
              autoComplete="email"
              required
            />
            <Input
              label="Phone (optional)"
              type="tel"
              value={phone}
              onChange={(event) => setPhone(event.target.value)}
              autoComplete="tel"
            />
            <Input
              label="Password (12-72 characters)"
              type="password"
              value={password}
              onChange={(event) => setPassword(event.target.value)}
              autoComplete="new-password"
              minLength={12}
              maxLength={72}
              required
            />
            <Button type="submit" className="w-full" disabled={loading}>
              {loading ? 'Creating account...' : 'Create patient account'}
            </Button>
          </form>

          <div className="mt-6 text-center">
            <p className="text-sm text-gray-600">
              Already registered?{' '}
              <Link to="/login" className="text-primary-600 hover:text-primary-700 font-medium">
                Sign in
              </Link>
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default RegisterPage;
