#!/usr/bin/env python3
"""Generate all CardioSight page components"""

import os
from pathlib import Path

PAGES_DIR = Path("frontend/src/pages")

PAGES = {
    "Doctor/DoctorDashboard.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import { Calendar, Users, Clock, CheckCircle } from 'lucide-react';
import api from '../../lib/api';
import { DashboardStats } from '../../types';

const DoctorDashboard: React.FC = () => {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchStats();
  }, []);

  const fetchStats = async () => {
    try {
      const response = await api.get('/dashboard/doctor');
      setStats(response.data);
    } catch (error) {
      console.error('Failed to fetch stats', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) return <div className="p-8">Loading...</div>;

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Doctor Dashboard</h1>
        <p className="text-gray-600 mt-1">CardioSight Medical Centre</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Total Appointments</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.total_appointments || 0}</p>
            </div>
            <Calendar className="text-primary-600" size={40} />
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Today</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.today_appointments || 0}</p>
            </div>
            <Clock className="text-teal-600" size={40} />
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Pending</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.pending_appointments || 0}</p>
            </div>
            <Users className="text-yellow-600" size={40} />
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Completed</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.completed_appointments || 0}</p>
            </div>
            <CheckCircle className="text-green-600" size={40} />
          </div>
        </Card>
      </div>

      <Card>
        <h2 className="text-xl font-semibold mb-4">Quick Actions</h2>
        <div className="grid grid-cols-2 gap-4">
          <a href="/doctor/ecg" className="p-4 border rounded-lg hover:bg-gray-50 transition-colors">
            <h3 className="font-medium">Analyze ECG</h3>
            <p className="text-sm text-gray-600">Upload and analyze ECG signals</p>
          </a>
          <a href="/doctor/appointments" className="p-4 border rounded-lg hover:bg-gray-50 transition-colors">
            <h3 className="font-medium">Manage Appointments</h3>
            <p className="text-sm text-gray-600">View and manage patient appointments</p>
          </a>
        </div>
      </Card>
    </div>
  );
};

export default DoctorDashboard;
""",

    "Doctor/ECGAnalysis.tsx": """import React, { useState } from 'react';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import { Upload, Activity, AlertCircle } from 'lucide-react';
import api from '../../lib/api';
import { ECGAnalysisResult } from '../../types';

const ECGAnalysis: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [patientRef, setPatientRef] = useState('');
  const [result, setResult] = useState<ECGAnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleAnalyze = async () => {
    if (!file) {
      setError('Please select an ECG file');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const formData = new FormData();
      formData.append('file', file);
      if (patientRef) formData.append('patient_reference', patientRef);

      const response = await api.post('/ecg/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });

      setResult(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Analysis failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-8 max-w-6xl mx-auto">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 flex items-center gap-2">
          <Activity /> ECG Analysis
        </h1>
        <p className="text-gray-600 mt-1">Upload 12-lead ECG for AI-assisted classification</p>
      </div>

      {error && (
        <Card className="mb-6 bg-red-50 border-red-200">
          <div className="flex items-center gap-2 text-red-700">
            <AlertCircle size={20} />
            <span>{error}</span>
          </div>
        </Card>
      )}

      <Card className="mb-6">
        <h2 className="text-xl font-semibold mb-4">Upload ECG</h2>
        
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium text-gray-700 mb-2">
              ECG File (CSV, 4096x12)
            </label>
            <input
              type="file"
              accept=".csv"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-semibold file:bg-primary-50 file:text-primary-700 hover:file:bg-primary-100"
            />
          </div>

          <Input
            label="Patient Reference (Optional)"
            value={patientRef}
            onChange={(e) => setPatientRef(e.target.value)}
            placeholder="Patient ID or Name"
          />

          <Button onClick={handleAnalyze} disabled={loading || !file}>
            {loading ? 'Analyzing...' : 'Analyze ECG'}
          </Button>
        </div>
      </Card>

      {result && (
        <Card>
          <h2 className="text-xl font-semibold mb-4">Analysis Results</h2>
          
          <div className="mb-6 p-4 bg-yellow-50 border border-yellow-200 rounded-lg">
            <p className="text-sm text-yellow-800">
              <strong>Disclaimer:</strong> AI-generated ECG classification is for clinical decision-support only. 
              Results must be interpreted by qualified medical professionals alongside clinical history.
            </p>
          </div>

          <div className="space-y-3">
            {result.conditions.map((condition) => (
              <div
                key={condition.abbreviation}
                className={`p-4 rounded-lg border-2 $\{
                  condition.positive ? 'border-red-300 bg-red-50' : 'border-gray-200 bg-gray-50'
                }`}
              >
                <div className="flex justify-between items-center">
                  <div>
                    <p className="font-semibold">{condition.condition}</p>
                    <p className="text-sm text-gray-600">{condition.abbreviation}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-2xl font-bold">
                      {(condition.probability * 100).toFixed(1)}%
                    </p>
                    <p className={`text-sm font-medium $\{
                      condition.positive ? 'text-red-600' : 'text-gray-600'
                    }`}>
                      {condition.positive ? 'Positive' : 'Negative'}
                    </p>
                  </div>
                </div>
              </div>
            ))}
          </div>

          <div className="mt-6 text-sm text-gray-600">
            <p>Model Version: {result.model_version}</p>
            <p>Inference Time: {result.inference_duration_ms.toFixed(2)}ms</p>
            <p>Analysis ID: {result.analysis_id}</p>
          </div>
        </Card>
      )}
    </div>
  );
};

export default ECGAnalysis;
""",

    "Doctor/ECGHistory.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import { FileText } from 'lucide-react';
import api from '../../lib/api';
import { ECGAnalysis } from '../../types';
import { formatDate } from '../../lib/utils';

const ECGHistory: React.FC = () => {
  const [analyses, setAnalyses] = useState<ECGAnalysis[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchHistory();
  }, []);

  const fetchHistory = async () => {
    try {
      const response = await api.get('/ecg/history');
      setAnalyses(response.data);
    } catch (error) {
      console.error('Failed to fetch history', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) return <div className="p-8">Loading...</div>;

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">ECG Analysis History</h1>
        <p className="text-gray-600 mt-1">View previous ECG analyses</p>
      </div>

      {analyses.length === 0 ? (
        <Card>
          <div className="text-center py-12">
            <FileText size={48} className="mx-auto text-gray-400 mb-4" />
            <p className="text-gray-600">No ECG analyses yet</p>
          </div>
        </Card>
      ) : (
        <div className="space-y-4">
          {analyses.map((analysis) => (
            <Card key={analysis.id}>
              <div className="flex justify-between items-start">
                <div>
                  <p className="font-semibold">Analysis #{analysis.id}</p>
                  <p className="text-sm text-gray-600">{formatDate(analysis.created_at)}</p>
                  {analysis.patient_reference && (
                    <p className="text-sm text-gray-600">Patient: {analysis.patient_reference}</p>
                  )}
                </div>
                <div className="text-right text-sm">
                  <p className="text-gray-600">Model: v{analysis.model_version}</p>
                  <p className="text-gray-600">{analysis.inference_duration_ms.toFixed(2)}ms</p>
                </div>
              </div>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
};

export default ECGHistory;
""",

    "Doctor/DoctorAppointments.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import api from '../../lib/api';
import { Appointment } from '../../types';
import { formatDate, formatTime } from '../../lib/utils';

const DoctorAppointments: React.FC = () => {
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [filter, setFilter] = useState<string>('all');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchAppointments();
  }, [filter]);

  const fetchAppointments = async () => {
    try {
      const params = filter !== 'all' ? { status_filter: filter } : {};
      const response = await api.get('/appointments/doctor', { params });
      setAppointments(response.data);
    } catch (error) {
      console.error('Failed to fetch appointments', error);
    } finally {
      setLoading(false);
    }
  };

  const updateStatus = async (id: number, status: string) => {
    try {
      await api.patch(`/appointments/${id}/status`, { status });
      fetchAppointments();
    } catch (error) {
      console.error('Failed to update status', error);
    }
  };

  if (loading) return <div className="p-8">Loading...</div>;

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Appointments</h1>
      </div>

      <div className="mb-6 flex gap-2">
        {['all', 'pending', 'confirmed', 'completed'].map((f) => (
          <button
            key={f}
            onClick={() => setFilter(f)}
            className={`px-4 py-2 rounded-lg font-medium capitalize $\{
              filter === f ? 'bg-primary-600 text-white' : 'bg-gray-200 text-gray-700'
            }`}
          >
            {f}
          </button>
        ))}
      </div>

      <div className="space-y-4">
        {appointments.map((apt) => (
          <Card key={apt.id}>
            <div className="flex justify-between items-start">
              <div>
                <p className="font-semibold">{apt.patient_name}</p>
                <p className="text-sm text-gray-600">
                  {formatDate(apt.appointment_date)} at {formatTime(apt.appointment_time)}
                </p>
                <p className="text-sm text-gray-600 mt-1">{apt.reason}</p>
                <span className={`inline-block mt-2 px-2 py-1 text-xs rounded $\{
                  apt.status === 'confirmed' ? 'bg-green-100 text-green-800' :
                  apt.status === 'pending' ? 'bg-yellow-100 text-yellow-800' :
                  'bg-gray-100 text-gray-800'
                }`}>
                  {apt.status}
                </span>
              </div>
              {apt.status === 'pending' && (
                <div className="flex gap-2">
                  <Button size="sm" onClick={() => updateStatus(apt.id, 'confirmed')}>
                    Confirm
                  </Button>
                  <Button size="sm" variant="danger" onClick={() => updateStatus(apt.id, 'rejected')}>
                    Reject
                  </Button>
                </div>
              )}
              {apt.status === 'confirmed' && (
                <Button size="sm" onClick={() => updateStatus(apt.id, 'completed')}>
                  Complete
                </Button>
              )}
            </div>
          </Card>
        ))}
      </div>
    </div>
  );
};

export default DoctorAppointments;
""",

    "Doctor/DoctorProfile.tsx": """import React from 'react';
import { Card } from '../../components/ui/Card';
import { useAuth } from '../../context/AuthContext';
import { User } from 'lucide-react';

const DoctorProfile: React.FC = () => {
  const { user } = useAuth();

  return (
    <div className="p-8 max-w-2xl">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Profile</h1>
      </div>

      <Card>
        <div className="flex items-center gap-4 mb-6">
          <div className="w-20 h-20 bg-primary-100 rounded-full flex items-center justify-center">
            <User size={40} className="text-primary-600" />
          </div>
          <div>
            <h2 className="text-2xl font-semibold">{user?.full_name}</h2>
            <p className="text-gray-600">{user?.doctor_profile?.specialization}</p>
          </div>
        </div>

        <div className="space-y-3">
          <div>
            <p className="text-sm font-medium text-gray-600">Email</p>
            <p className="text-gray-900">{user?.email}</p>
          </div>
          <div>
            <p className="text-sm font-medium text-gray-600">Phone</p>
            <p className="text-gray-900">{user?.phone || 'Not provided'}</p>
          </div>
          <div>
            <p className="text-sm font-medium text-gray-600">Experience</p>
            <p className="text-gray-900">{user?.doctor_profile?.experience_years} years</p>
          </div>
          <div>
            <p className="text-sm font-medium text-gray-600">Working Days</p>
            <p className="text-gray-900">{user?.doctor_profile?.working_days}</p>
          </div>
        </div>
      </Card>
    </div>
  );
};

export default DoctorProfile;
""",

    "Patient/PatientDashboard.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import { Calendar, Clock } from 'lucide-react';
import api from '../../lib/api';
import { DashboardStats } from '../../types';

const PatientDashboard: React.FC = () => {
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchStats();
  }, []);

  const fetchStats = async () => {
    try {
      const response = await api.get('/dashboard/patient');
      setStats(response.data);
    } catch (error) {
      console.error('Failed to fetch stats', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) return <div className="p-8">Loading...</div>;

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Patient Dashboard</h1>
        <p className="text-gray-600 mt-1">CardioSight Medical Centre</p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mb-8">
        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Upcoming</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.upcoming_appointments || 0}</p>
            </div>
            <Calendar className="text-teal-600" size={40} />
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Pending</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.pending_appointments || 0}</p>
            </div>
            <Clock className="text-yellow-600" size={40} />
          </div>
        </Card>

        <Card>
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm text-gray-600">Completed</p>
              <p className="text-3xl font-bold text-gray-900 mt-1">{stats?.completed_appointments || 0}</p>
            </div>
            <Calendar className="text-green-600" size={40} />
          </div>
        </Card>
      </div>

      <Card>
        <h2 className="text-xl font-semibold mb-4">Quick Actions</h2>
        <div className="space-y-3">
          <a href="/patient/book" className="block p-4 border rounded-lg hover:bg-gray-50 transition-colors">
            <h3 className="font-medium">Book Appointment</h3>
            <p className="text-sm text-gray-600">Schedule a consultation with our doctors</p>
          </a>
          <a href="/patient/appointments" className="block p-4 border rounded-lg hover:bg-gray-50 transition-colors">
            <h3 className="font-medium">View Appointments</h3>
            <p className="text-sm text-gray-600">Check your appointment history and status</p>
          </a>
        </div>
      </Card>
    </div>
  );
};

export default PatientDashboard;
""",

    "Patient/BookAppointment.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import api from '../../lib/api';
import { Doctor, TimeSlot } from '../../types';
import { useNavigate } from 'react-router-dom';

const BookAppointment: React.FC = () => {
  const [doctors, setDoctors] = useState<Doctor[]>([]);
  const [selectedDoctor, setSelectedDoctor] = useState<number | null>(null);
  const [date, setDate] = useState('');
  const [slots, setSlots] = useState<TimeSlot[]>([]);
  const [selectedSlot, setSelectedSlot] = useState('');
  const [reason, setReason] = useState('');
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    fetchDoctors();
  }, []);

  useEffect(() => {
    if (selectedDoctor && date) {
      fetchSlots();
    }
  }, [selectedDoctor, date]);

  const fetchDoctors = async () => {
    try {
      const response = await api.get('/doctors');
      setDoctors(response.data);
    } catch (error) {
      console.error('Failed to fetch doctors', error);
    }
  };

  const fetchSlots = async () => {
    try {
      const response = await api.get(`/doctors/${selectedDoctor}/availability?date_str=${date}`);
      setSlots(response.data.slots || []);
    } catch (error) {
      console.error('Failed to fetch slots', error);
    }
  };

  const handleBook = async () => {
    if (!selectedDoctor || !date || !selectedSlot) {
      alert('Please select doctor, date, and time');
      return;
    }

    setLoading(true);
    try {
      await api.post('/appointments', {
        doctor_id: selectedDoctor,
        hospital_id: 1,
        appointment_date: date,
        appointment_time: selectedSlot,
        reason,
      });
      alert('Appointment booked successfully!');
      navigate('/patient/appointments');
    } catch (error: any) {
      alert(error.response?.data?.detail || 'Booking failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="p-8 max-w-4xl mx-auto">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Book Appointment</h1>
        <p className="text-gray-600 mt-1">CardioSight Medical Centre, Bengaluru</p>
      </div>

      <Card className="mb-6">
        <h2 className="text-xl font-semibold mb-4">Select Doctor</h2>
        <div className="grid gap-4">
          {doctors.map((doctor) => (
            <div
              key={doctor.id}
              onClick={() => setSelectedDoctor(doctor.id)}
              className={`p-4 border-2 rounded-lg cursor-pointer transition-colors $\{
                selectedDoctor === doctor.id ? 'border-teal-600 bg-teal-50' : 'border-gray-200 hover:border-teal-300'
              }`}
            >
              <p className="font-semibold">{doctor.full_name}</p>
              <p className="text-sm text-gray-600">{doctor.specialization}</p>
              <p className="text-xs text-gray-500 mt-1">Working: {doctor.working_days}</p>
            </div>
          ))}
        </div>
      </Card>

      {selectedDoctor && (
        <Card className="mb-6">
          <h2 className="text-xl font-semibold mb-4">Select Date</h2>
          <Input
            type="date"
            value={date}
            onChange={(e) => setDate(e.target.value)}
            min={new Date().toISOString().split('T')[0]}
          />
        </Card>
      )}

      {slots.length > 0 && (
        <Card className="mb-6">
          <h2 className="text-xl font-semibold mb-4">Select Time</h2>
          <div className="grid grid-cols-4 gap-3">
            {slots.map((slot) => (
              <button
                key={slot.time}
                onClick={() => slot.available && setSelectedSlot(slot.time)}
                disabled={!slot.available}
                className={`p-3 rounded-lg border-2 transition-colors $\{
                  !slot.available ? 'border-gray-200 text-gray-400 cursor-not-allowed' :
                  selectedSlot === slot.time ? 'border-teal-600 bg-teal-50 text-teal-900' :
                  'border-gray-300 hover:border-teal-400'
                }`}
              >
                {slot.time}
              </button>
            ))}
          </div>
        </Card>
      )}

      {selectedSlot && (
        <Card className="mb-6">
          <h2 className="text-xl font-semibold mb-4">Reason for Visit (Optional)</h2>
          <textarea
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            className="w-full px-3 py-2 border border-gray-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-teal-500"
            rows={4}
            placeholder="Describe your symptoms or reason for consultation..."
          />
        </Card>
      )}

      {selectedSlot && (
        <Button onClick={handleBook} disabled={loading} className="w-full">
          {loading ? 'Booking...' : 'Confirm Appointment'}
        </Button>
      )}
    </div>
  );
};

export default BookAppointment;
""",

    "Patient/PatientAppointments.tsx": """import React, { useEffect, useState } from 'react';
import { Card } from '../../components/ui/Card';
import api from '../../lib/api';
import { Appointment } from '../../types';
import { formatDate, formatTime } from '../../lib/utils';

const PatientAppointments: React.FC = () => {
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetchAppointments();
  }, []);

  const fetchAppointments = async () => {
    try {
      const response = await api.get('/appointments/my');
      setAppointments(response.data);
    } catch (error) {
      console.error('Failed to fetch appointments', error);
    } finally {
      setLoading(false);
    }
  };

  if (loading) return <div className="p-8">Loading...</div>;

  return (
    <div className="p-8">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">My Appointments</h1>
      </div>

      <div className="space-y-4">
        {appointments.length === 0 ? (
          <Card>
            <p className="text-center text-gray-600 py-8">No appointments yet</p>
          </Card>
        ) : (
          appointments.map((apt) => (
            <Card key={apt.id}>
              <div className="flex justify-between items-start">
                <div>
                  <p className="font-semibold">{apt.doctor_name}</p>
                  <p className="text-sm text-gray-600">{apt.doctor_specialization}</p>
                  <p className="text-sm text-gray-600 mt-2">
                    {formatDate(apt.appointment_date)} at {formatTime(apt.appointment_time)}
                  </p>
                  <p className="text-sm text-gray-600">{apt.hospital_name}</p>
                </div>
                <span className={`px-3 py-1 text-sm rounded-full $\{
                  apt.status === 'confirmed' ? 'bg-green-100 text-green-800' :
                  apt.status === 'pending' ? 'bg-yellow-100 text-yellow-800' :
                  apt.status === 'completed' ? 'bg-blue-100 text-blue-800' :
                  'bg-gray-100 text-gray-800'
                }`}>
                  {apt.status}
                </span>
              </div>
            </Card>
          ))
        )}
      </div>
    </div>
  );
};

export default PatientAppointments;
""",

    "Patient/PatientProfile.tsx": """import React from 'react';
import { Card } from '../../components/ui/Card';
import { useAuth } from '../../context/AuthContext';
import { User } from 'lucide-react';

const PatientProfile: React.FC = () => {
  const { user } = useAuth();

  return (
    <div className="p-8 max-w-2xl">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900">Profile</h1>
      </div>

      <Card>
        <div className="flex items-center gap-4 mb-6">
          <div className="w-20 h-20 bg-teal-100 rounded-full flex items-center justify-center">
            <User size={40} className="text-teal-600" />
          </div>
          <div>
            <h2 className="text-2xl font-semibold">{user?.full_name}</h2>
            <p className="text-gray-600">Patient</p>
          </div>
        </div>

        <div className="space-y-3">
          <div>
            <p className="text-sm font-medium text-gray-600">Email</p>
            <p className="text-gray-900">{user?.email}</p>
          </div>
          <div>
            <p className="text-sm font-medium text-gray-600">Phone</p>
            <p className="text-gray-900">{user?.phone || 'Not provided'}</p>
          </div>
          {user?.patient_profile?.age && (
            <div>
              <p className="text-sm font-medium text-gray-600">Age</p>
              <p className="text-gray-900">{user.patient_profile.age} years</p>
            </div>
          )}
          {user?.patient_profile?.gender && (
            <div>
              <p className="text-sm font-medium text-gray-600">Gender</p>
              <p className="text-gray-900">{user.patient_profile.gender}</p>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};

export default PatientProfile;
""",
}

def create_pages():
    for file_path, content in PAGES.items():
        full_path = PAGES_DIR / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Created: {full_path}")

if __name__ == "__main__":
    print("Generating CardioSight page components...")
    create_pages()
    print("\nAll page components created successfully!")
