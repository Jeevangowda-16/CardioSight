import React, { FormEvent, useCallback, useEffect, useState } from 'react';
import { LogOut, RefreshCw, ShieldCheck, UserPlus, Users } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import { useAuth } from '../../context/AuthContext';
import api from '../../lib/api';
import {
  AdminDoctor,
  AdminHospital,
  AdminPatientRecord,
  IssuedPatientRecord,
  ProvisionedDoctor,
} from '../../types';

type PatientForm = {
  hospital_id: string;
  record_number: string;
  full_name: string;
  contact_email: string;
  contact_phone: string;
  age: string;
  gender: string;
};

type DoctorForm = {
  hospital_id: string;
  full_name: string;
  email: string;
  phone: string;
  specialization: string;
  medical_registration_number: string;
  experience_years: string;
};

type SetupLink = {
  setup_url: string;
  expires_at: string;
};

const emptyPatientForm: PatientForm = {
  hospital_id: '',
  record_number: '',
  full_name: '',
  contact_email: '',
  contact_phone: '',
  age: '',
  gender: '',
};

const emptyDoctorForm: DoctorForm = {
  hospital_id: '',
  full_name: '',
  email: '',
  phone: '',
  specialization: '',
  medical_registration_number: '',
  experience_years: '0',
};

const getErrorMessage = (error: unknown, fallback: string): string => {
  const detail = (
    error as { response?: { data?: { detail?: string } } }
  ).response?.data?.detail;
  return detail || fallback;
};

const AdminDashboard: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [hospitals, setHospitals] = useState<AdminHospital[]>([]);
  const [doctors, setDoctors] = useState<AdminDoctor[]>([]);
  const [records, setRecords] = useState<AdminPatientRecord[]>([]);
  const [patientForm, setPatientForm] = useState(emptyPatientForm);
  const [doctorForm, setDoctorForm] = useState(emptyDoctorForm);
  const [issuedPatient, setIssuedPatient] = useState<IssuedPatientRecord | null>(null);
  const [provisionedDoctor, setProvisionedDoctor] = useState<ProvisionedDoctor | null>(null);
  const [reissuedSetupLink, setReissuedSetupLink] = useState<SetupLink | null>(null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [loading, setLoading] = useState(true);
  const [savingPatient, setSavingPatient] = useState(false);
  const [savingDoctor, setSavingDoctor] = useState(false);

  const loadData = useCallback(async () => {
    setError('');
    try {
      const [hospitalResponse, doctorResponse, recordResponse] = await Promise.all([
        api.get<AdminHospital[]>('/admin/hospitals'),
        api.get<AdminDoctor[]>('/admin/doctors'),
        api.get<AdminPatientRecord[]>('/admin/patient-records'),
      ]);
      setHospitals(hospitalResponse.data);
      setDoctors(doctorResponse.data);
      setRecords(recordResponse.data);
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not load admin data.'));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  const createPatientRecord = async (event: FormEvent) => {
    event.preventDefault();
    setSavingPatient(true);
    setError('');
    setNotice('');
    setIssuedPatient(null);
    try {
      const response = await api.post<IssuedPatientRecord>('/admin/patient-records', {
        hospital_id: Number(patientForm.hospital_id || selectedHospitalId),
        record_number: patientForm.record_number,
        full_name: patientForm.full_name,
        contact_email: patientForm.contact_email || undefined,
        contact_phone: patientForm.contact_phone || undefined,
        age: patientForm.age ? Number(patientForm.age) : undefined,
        gender: patientForm.gender || undefined,
      });
      setIssuedPatient(response.data);
      setPatientForm({ ...emptyPatientForm, hospital_id: patientForm.hospital_id });
      setNotice('Hospital record created. Copy the code now; it will not be shown again.');
      await loadData();
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not create the hospital record.'));
    } finally {
      setSavingPatient(false);
    }
  };

  const reissuePatientCode = async (recordId: number) => {
    setError('');
    setNotice('');
    setIssuedPatient(null);
    try {
      const response = await api.post<IssuedPatientRecord>(
        `/admin/patient-records/${recordId}/registration-code`,
      );
      setIssuedPatient(response.data);
      setNotice('A new one-time code was issued. Previous unused codes are invalid.');
      await loadData();
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not issue a registration code.'));
    }
  };

  const provisionDoctor = async (event: FormEvent) => {
    event.preventDefault();
    setSavingDoctor(true);
    setError('');
    setNotice('');
    setProvisionedDoctor(null);
    setReissuedSetupLink(null);
    try {
      const response = await api.post<ProvisionedDoctor>('/admin/doctors', {
        hospital_id: Number(doctorForm.hospital_id || selectedHospitalId),
        full_name: doctorForm.full_name,
        email: doctorForm.email,
        phone: doctorForm.phone || undefined,
        specialization: doctorForm.specialization,
        medical_registration_number: doctorForm.medical_registration_number || undefined,
        experience_years: Number(doctorForm.experience_years),
      });
      setProvisionedDoctor(response.data);
      setReissuedSetupLink(null);
      setDoctorForm({ ...emptyDoctorForm, hospital_id: doctorForm.hospital_id });
      setNotice('Doctor account created. Share the setup link securely; it is shown once.');
      await loadData();
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not provision the doctor account.'));
    } finally {
      setSavingDoctor(false);
    }
  };

  const updateDoctorStatus = async (doctor: AdminDoctor) => {
    setError('');
    setNotice('');
    try {
      await api.patch(`/admin/doctors/${doctor.user_id}/status`, {
        is_active: !doctor.is_active,
      });
      setNotice(doctor.is_active ? 'Doctor account disabled.' : 'Doctor account enabled.');
      await loadData();
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not update doctor status.'));
    }
  };

  const reissueDoctorSetupLink = async (doctorId: number) => {
    setError('');
    setNotice('');
    setProvisionedDoctor(null);
    setReissuedSetupLink(null);
    try {
      const response = await api.post<SetupLink>(
        `/admin/doctors/${doctorId}/setup-link`,
      );
      setReissuedSetupLink(response.data);
      setNotice('A new setup link was issued; earlier unused links are invalid.');
      await loadData();
    } catch (requestError: unknown) {
      setError(getErrorMessage(requestError, 'Could not issue a setup link.'));
    }
  };

  const copyToClipboard = async (value: string) => {
    try {
      await navigator.clipboard.writeText(value);
      setNotice('Copied to clipboard.');
    } catch {
      setError('Clipboard access is unavailable. Select and copy the displayed value.');
    }
  };

  const selectedHospitalId = hospitals[0]?.id.toString() || '';

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="bg-slate-950 text-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-5">
          <div className="flex items-center gap-3">
            <ShieldCheck className="text-teal-300" size={28} />
            <div>
              <h1 className="text-xl font-semibold">CardioSight Admin</h1>
              <p className="text-sm text-slate-300">Super Admin · {user?.full_name}</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <Button variant="outline" size="sm" onClick={() => void loadData()}>
              <span className="inline-flex items-center gap-2"><RefreshCw size={15} /> Refresh</span>
            </Button>
            <button
              onClick={handleLogout}
              className="inline-flex items-center gap-2 text-sm text-slate-200 hover:text-white"
            >
              <LogOut size={16} /> Sign out
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-8">
        {(error || notice) && (
          <div
            role={error ? 'alert' : 'status'}
            className={`rounded-lg border px-4 py-3 text-sm ${
              error
                ? 'border-red-200 bg-red-50 text-red-800'
                : 'border-teal-200 bg-teal-50 text-teal-900'
            }`}
          >
            {error || notice}
          </div>
        )}

        <section className="grid gap-6 xl:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-5 flex items-center gap-3">
              <div className="rounded-lg bg-teal-50 p-2 text-teal-700"><Users size={20} /></div>
              <div>
                <h2 className="text-lg font-semibold text-slate-900">Register hospital patient</h2>
                <p className="text-sm text-slate-500">Creates a record and issues one expiring signup code.</p>
              </div>
            </div>
            <form onSubmit={createPatientRecord} className="grid gap-4 sm:grid-cols-2">
              <label className="text-sm font-medium text-slate-700">
                Hospital
                <select
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2"
                  value={patientForm.hospital_id || selectedHospitalId}
                  onChange={(event) => setPatientForm({ ...patientForm, hospital_id: event.target.value })}
                  required
                >
                  {hospitals.map((hospital) => (
                    <option key={hospital.id} value={hospital.id}>{hospital.name} (#{hospital.id})</option>
                  ))}
                </select>
              </label>
              <Input
                label="Hospital record number"
                value={patientForm.record_number}
                onChange={(event) => setPatientForm({ ...patientForm, record_number: event.target.value })}
                required
              />
              <Input
                label="Patient name"
                value={patientForm.full_name}
                onChange={(event) => setPatientForm({ ...patientForm, full_name: event.target.value })}
                required
              />
              <Input
                label="Contact email (optional)"
                type="email"
                value={patientForm.contact_email}
                onChange={(event) => setPatientForm({ ...patientForm, contact_email: event.target.value })}
              />
              <Input
                label="Phone (optional)"
                value={patientForm.contact_phone}
                onChange={(event) => setPatientForm({ ...patientForm, contact_phone: event.target.value })}
              />
              <div className="grid grid-cols-2 gap-3">
                <Input
                  label="Age (optional)"
                  type="number"
                  min={0}
                  max={130}
                  value={patientForm.age}
                  onChange={(event) => setPatientForm({ ...patientForm, age: event.target.value })}
                />
                <Input
                  label="Gender (optional)"
                  value={patientForm.gender}
                  onChange={(event) => setPatientForm({ ...patientForm, gender: event.target.value })}
                />
              </div>
              <div className="sm:col-span-2">
                <Button type="submit" disabled={savingPatient || hospitals.length === 0}>
                  {savingPatient ? 'Creating record...' : 'Create record and issue code'}
                </Button>
              </div>
            </form>

            {issuedPatient && (
              <div className="mt-5 rounded-lg border border-amber-200 bg-amber-50 p-4">
                <p className="font-semibold text-amber-950">One-time patient registration code</p>
                <p className="mt-1 break-all font-mono text-lg text-amber-900">
                  {issuedPatient.registration_code}
                </p>
                <p className="mt-1 text-xs text-amber-900">
                  Expires {new Date(issuedPatient.registration_code_expires_at || '').toLocaleString()}.
                  It is stored as a hash and cannot be retrieved later.
                </p>
                <Button
                  size="sm"
                  className="mt-3"
                  onClick={() => void copyToClipboard(issuedPatient.registration_code)}
                >
                  Copy code
                </Button>
              </div>
            )}
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-5 flex items-center gap-3">
              <div className="rounded-lg bg-blue-50 p-2 text-blue-700"><UserPlus size={20} /></div>
              <div>
                <h2 className="text-lg font-semibold text-slate-900">Provision doctor account</h2>
                <p className="text-sm text-slate-500">Doctors set their own password using a one-time link.</p>
              </div>
            </div>
            <form onSubmit={provisionDoctor} className="grid gap-4 sm:grid-cols-2">
              <Input
                label="Doctor name"
                value={doctorForm.full_name}
                onChange={(event) => setDoctorForm({ ...doctorForm, full_name: event.target.value })}
                required
              />
              <Input
                label="Email"
                type="email"
                value={doctorForm.email}
                onChange={(event) => setDoctorForm({ ...doctorForm, email: event.target.value })}
                required
              />
              <Input
                label="Specialization"
                value={doctorForm.specialization}
                onChange={(event) => setDoctorForm({ ...doctorForm, specialization: event.target.value })}
                required
              />
              <label className="text-sm font-medium text-slate-700">
                Hospital
                <select
                  className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2"
                  value={doctorForm.hospital_id || selectedHospitalId}
                  onChange={(event) => setDoctorForm({ ...doctorForm, hospital_id: event.target.value })}
                  required
                >
                  {hospitals.map((hospital) => (
                    <option key={hospital.id} value={hospital.id}>{hospital.name} (#{hospital.id})</option>
                  ))}
                </select>
              </label>
              <Input
                label="Medical registration number (optional)"
                value={doctorForm.medical_registration_number}
                onChange={(event) => setDoctorForm({ ...doctorForm, medical_registration_number: event.target.value })}
              />
              <Input
                label="Phone (optional)"
                value={doctorForm.phone}
                onChange={(event) => setDoctorForm({ ...doctorForm, phone: event.target.value })}
              />
              <Input
                label="Years of experience"
                type="number"
                min={0}
                max={80}
                value={doctorForm.experience_years}
                onChange={(event) => setDoctorForm({ ...doctorForm, experience_years: event.target.value })}
                required
              />
              <div className="sm:col-span-2">
                <Button type="submit" disabled={savingDoctor || hospitals.length === 0}>
                  {savingDoctor ? 'Provisioning...' : 'Create doctor account'}
                </Button>
              </div>
            </form>

            {(provisionedDoctor || reissuedSetupLink) && (
              <div className="mt-5 rounded-lg border border-blue-200 bg-blue-50 p-4">
                <p className="font-semibold text-blue-950">
                  Password setup link{provisionedDoctor ? ` for ${provisionedDoctor.full_name}` : ''}
                </p>
                <p className="mt-2 break-all font-mono text-sm text-blue-900">
                  {provisionedDoctor?.setup_url || reissuedSetupLink?.setup_url}
                </p>
                <p className="mt-1 text-xs text-blue-900">
                  Share this link securely. It expires {provisionedDoctor
                    ? new Date(provisionedDoctor.setup_expires_at).toLocaleString()
                    : reissuedSetupLink
                      ? new Date(reissuedSetupLink.expires_at).toLocaleString()
                      : ''} and is shown only once.
                </p>
                <Button
                  size="sm"
                  className="mt-3"
                  onClick={() => {
                    const link = provisionedDoctor?.setup_url || reissuedSetupLink?.setup_url;
                    if (link) void copyToClipboard(link);
                  }}
                >
                  Copy setup link
                </Button>
              </div>
            )}
          </div>
        </section>

        <section className="grid gap-6 xl:grid-cols-2">
          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="border-b border-slate-200 px-6 py-4">
              <h2 className="font-semibold text-slate-900">Doctor accounts</h2>
            </div>
            {loading ? <p className="p-6 text-sm text-slate-500">Loading...</p> : (
              <div className="divide-y divide-slate-100">
                {doctors.map((doctor) => (
                  <div key={doctor.user_id} className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
                    <div>
                      <p className="font-medium text-slate-900">{doctor.full_name}</p>
                      <p className="text-sm text-slate-500">{doctor.email} · {doctor.specialization}</p>
                      <p className="mt-1 text-xs text-slate-500">
                        {doctor.is_active ? 'Active' : 'Disabled'}
                        {doctor.setup_pending ? ' · Password setup pending' : ''}
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <Button
                        size="sm"
                        variant={doctor.is_active ? 'danger' : 'secondary'}
                        onClick={() => void updateDoctorStatus(doctor)}
                      >
                        {doctor.is_active ? 'Disable' : 'Enable'}
                      </Button>
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => void reissueDoctorSetupLink(doctor.user_id)}
                      >
                        Reissue setup
                      </Button>
                    </div>
                  </div>
                ))}
                {doctors.length === 0 && <p className="p-6 text-sm text-slate-500">No doctor accounts yet.</p>}
              </div>
            )}
          </div>

          <div className="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
            <div className="border-b border-slate-200 px-6 py-4">
              <h2 className="font-semibold text-slate-900">Hospital patient records</h2>
            </div>
            {loading ? <p className="p-6 text-sm text-slate-500">Loading...</p> : (
              <div className="divide-y divide-slate-100">
                {records.map((record) => (
                  <div key={record.id} className="flex flex-wrap items-center justify-between gap-3 px-6 py-4">
                    <div>
                      <p className="font-medium text-slate-900">{record.full_name}</p>
                      <p className="text-sm text-slate-500">
                        {record.record_number} · Hospital #{record.hospital_id}
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        {record.linked_to_account
                          ? 'Linked to patient account'
                          : record.registration_code_expires_at
                            ? `Code expires ${new Date(record.registration_code_expires_at).toLocaleString()}`
                            : 'No active registration code'}
                      </p>
                    </div>
                    {!record.linked_to_account && (
                      <Button
                        size="sm"
                        variant="outline"
                        onClick={() => void reissuePatientCode(record.id)}
                      >
                        Issue new code
                      </Button>
                    )}
                  </div>
                ))}
                {records.length === 0 && <p className="p-6 text-sm text-slate-500">No patient records yet.</p>}
              </div>
            )}
          </div>
        </section>
      </main>
    </div>
  );
};

export default AdminDashboard;
