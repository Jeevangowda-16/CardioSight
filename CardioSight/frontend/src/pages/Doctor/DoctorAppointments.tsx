import React, { useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import api from '../../lib/api';
import {
  Appointment,
  PrescriptionMedicationDraft,
  PrescriptionPatientContextDraft,
  SUPPORTED_PRESCRIPTION_DRUGS,
} from '../../types';
import { formatDate, formatTime } from '../../lib/utils';

const emptyMedication = (): PrescriptionMedicationDraft => ({
  drug_name: '',
  dose: '',
  frequency: '',
  duration: '',
  instructions: '',
});

const emptyPatientContext = (): PrescriptionPatientContextDraft => ({
  age: '',
  known_allergies: '',
  current_medicines: '',
  medical_conditions: '',
});

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function prescriptionErrorMessage(error: unknown): string {
  if (!isAxiosError<{ detail?: unknown }>(error)) {
    return error instanceof Error ? error.message : 'Could not save this prescription.';
  }

  const detail = error.response?.data?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map((issue) => {
      if (!isRecord(issue)) return '';
      const message = typeof issue.msg === 'string' ? issue.msg : '';
      const location = Array.isArray(issue.loc)
        ? issue.loc
          .filter((part): part is string | number => (
            typeof part === 'string' || typeof part === 'number'
          ))
          .join('.')
        : '';
      return message ? `${location ? `${location}: ` : ''}${message}` : '';
    }).filter(Boolean);

    if (messages.length > 0) return messages.join('; ');
  }

  return error.message || 'Could not save this prescription.';
}

const DoctorAppointments: React.FC = () => {
  const [appointments, setAppointments] = useState<Appointment[]>([]);
  const [filter, setFilter] = useState<string>('all');
  const [loading, setLoading] = useState(true);
  const [appointmentsError, setAppointmentsError] = useState('');
  const [prescribingAppointment, setPrescribingAppointment] = useState<number | null>(null);
  const [medications, setMedications] = useState<PrescriptionMedicationDraft[]>([emptyMedication()]);
  const [patientContext, setPatientContext] = useState<PrescriptionPatientContextDraft>(emptyPatientContext());
  const [prescriptionNotes, setPrescriptionNotes] = useState('');
  const [prescriptionError, setPrescriptionError] = useState('');
  const prescriptionAppointments = appointments.filter((appointment) => (
    (appointment.status === 'confirmed' || appointment.status === 'completed')
    && !appointment.has_prescription
  ));

  useEffect(() => {
    fetchAppointments();
  }, [filter]);

  const fetchAppointments = async () => {
    setAppointmentsError('');
    try {
      const params = filter !== 'all' ? { status_filter: filter } : {};
      const response = await api.get('/appointments/doctor', { params });
      setAppointments(response.data);
    } catch (error) {
      console.error('Failed to fetch appointments', error);
      setAppointmentsError(
        isAxiosError<{ detail?: string }>(error)
          ? error.response?.data?.detail || error.message
          : 'Could not load appointments.',
      );
    } finally {
      setLoading(false);
    }
  };

  const updateStatus = async (id: number, status: string) => {
    try {
      await api.patch(`/appointments/${id}/status`, { status });
      await fetchAppointments();
    } catch (error) {
      console.error('Failed to update status', error);
      setAppointmentsError(
        isAxiosError<{ detail?: string }>(error)
          ? error.response?.data?.detail || error.message
          : 'Could not update this appointment.',
      );
    }
  };

  const openPrescriptionForm = (appointmentId: number) => {
    setPrescribingAppointment(appointmentId);
    setMedications([emptyMedication()]);
    setPatientContext(emptyPatientContext());
    setPrescriptionNotes('');
    setPrescriptionError('');
  };

  const updateMedication = (
    index: number,
    field: keyof PrescriptionMedicationDraft,
    value: string,
  ) => {
    setMedications((current) => current.map((medication, medicationIndex) => (
      medicationIndex === index
        ? { ...medication, [field]: value }
        : medication
    )));
  };

  const submitPrescription = async (appointmentId: number) => {
    setPrescriptionError('');
    try {
      await api.post(`/appointments/${appointmentId}/prescription`, {
        patient_context: {
          age: patientContext.age.trim() ? Number(patientContext.age) : null,
          known_allergies: patientContext.known_allergies.trim() || null,
          current_medicines: patientContext.current_medicines.trim() || null,
          medical_conditions: patientContext.medical_conditions.trim() || null,
        },
        medications: medications.map((medication) => ({
          ...medication,
          instructions: medication.instructions.trim() || null,
        })),
        notes: prescriptionNotes.trim() || null,
      });
      setAppointments((current) => current.map((appointment) => (
        appointment.id === appointmentId
          ? { ...appointment, has_prescription: true }
          : appointment
      )));
      setPrescribingAppointment(null);
      setPrescriptionError('');
      await fetchAppointments();
    } catch (error: unknown) {
      setPrescriptionError(prescriptionErrorMessage(error));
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
            className={`px-4 py-2 rounded-lg font-medium capitalize ${
              filter === f ? 'bg-primary-600 text-white' : 'bg-gray-200 text-gray-700'
            }`}
          >
            {f}
          </button>
        ))}
      </div>

      {appointmentsError && (
        <p className="mb-4 rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
          {appointmentsError}
        </p>
      )}

      <Card className="mb-6">
        <label className="block text-sm font-medium text-gray-700" htmlFor="prescription-patient">
          Select a confirmed patient for a prescription
        </label>
        <select
          id="prescription-patient"
          value={prescribingAppointment ?? ''}
          onChange={(event) => {
            const appointmentId = Number(event.target.value);
            if (appointmentId) {
              openPrescriptionForm(appointmentId);
            } else {
              setPrescribingAppointment(null);
            }
          }}
          className="input mt-2"
        >
          <option value="">Choose patient and appointment</option>
          {prescriptionAppointments.map((appointment) => (
            <option key={appointment.id} value={appointment.id}>
              {appointment.patient_name} · {formatDate(appointment.appointment_date)}
            </option>
          ))}
        </select>
        {prescriptionAppointments.length === 0 && (
          <p className="mt-2 text-sm text-gray-600">
            Confirm an appointment first. Confirmed and completed patients without a prescription appear here.
          </p>
        )}
      </Card>

      <div className="space-y-4">
        {appointments.length === 0 && !appointmentsError && (
          <Card>
            <p className="py-4 text-center text-sm text-gray-600">
              {filter === 'all' ? 'No appointments have been booked yet.' : `No ${filter} appointments.`}
            </p>
          </Card>
        )}
        {appointments.map((apt) => (
          <Card key={apt.id}>
            <div className="flex justify-between items-start">
              <div>
                <p className="font-semibold">{apt.patient_name}</p>
                <p className="text-sm text-gray-600">
                  {formatDate(apt.appointment_date)} at {formatTime(apt.appointment_time)}
                </p>
                <p className="text-sm text-gray-600 mt-1">{apt.reason}</p>
                <span                 className={`inline-block mt-2 px-2 py-1 text-xs rounded ${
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
                <div className="flex gap-2">
                  <Button size="sm" onClick={() => updateStatus(apt.id, 'completed')}>
                    Complete
                  </Button>
                  {!apt.has_prescription && (
                    <Button size="sm" onClick={() => openPrescriptionForm(apt.id)}>
                      Write prescription
                    </Button>
                  )}
                </div>
              )}
              {apt.status === 'completed' && !apt.has_prescription && (
                <Button size="sm" onClick={() => openPrescriptionForm(apt.id)}>
                  Write prescription
                </Button>
              )}
              {apt.has_prescription && (
                <span className="text-sm font-medium text-green-700">
                  Prescription completed
                </span>
              )}
            </div>
            {prescribingAppointment === apt.id && (
              <div className="mt-5 border-t border-gray-100 pt-5">
                <h2 className="mb-4 text-lg font-semibold text-gray-900">
                  Prescription for {apt.patient_name} (up to {SUPPORTED_PRESCRIPTION_DRUGS.length} supported drugs)
                </h2>
                <form
                  className="space-y-4"
                  onSubmit={(event) => {
                    event.preventDefault();
                    void submitPrescription(apt.id);
                  }}
                >
                  <section className="rounded-lg border border-blue-100 bg-blue-50 p-4">
                    <h3 className="font-medium text-gray-900">Patient context (optional)</h3>
                    <p className="mt-1 text-xs text-gray-600">
                      This information is recorded on the prescription and shown in its safety PDF. Do not enter names or record numbers.
                    </p>
                    <div className="mt-3 grid gap-3 md:grid-cols-2">
                      <Input
                        label="Age"
                        type="number"
                        min={0}
                        max={130}
                        step={1}
                        value={patientContext.age}
                        onChange={(event) => setPatientContext((current) => ({
                          ...current,
                          age: event.target.value,
                        }))}
                        placeholder="Age in years"
                      />
                      <label className="text-sm font-medium text-gray-700">
                        Known allergies
                        <textarea
                          value={patientContext.known_allergies}
                          onChange={(event) => setPatientContext((current) => ({
                            ...current,
                            known_allergies: event.target.value,
                          }))}
                          maxLength={500}
                          rows={2}
                          className="input mt-1"
                          placeholder="List known allergies, or leave blank"
                        />
                      </label>
                      <label className="text-sm font-medium text-gray-700">
                        Current medicines
                        <textarea
                          value={patientContext.current_medicines}
                          onChange={(event) => setPatientContext((current) => ({
                            ...current,
                            current_medicines: event.target.value,
                          }))}
                          maxLength={500}
                          rows={2}
                          className="input mt-1"
                          placeholder="List current medicines, or leave blank"
                        />
                      </label>
                      <label className="text-sm font-medium text-gray-700">
                        Relevant medical conditions
                        <textarea
                          value={patientContext.medical_conditions}
                          onChange={(event) => setPatientContext((current) => ({
                            ...current,
                            medical_conditions: event.target.value,
                          }))}
                          maxLength={500}
                          rows={2}
                          className="input mt-1"
                          placeholder="List relevant conditions, or leave blank"
                        />
                      </label>
                    </div>
                  </section>
                  {medications.map((medication, index) => (
                    <div key={index} className="rounded-lg border border-gray-200 p-4">
                      <div className="mb-3 flex items-center justify-between">
                        <h3 className="font-medium text-gray-800">Medicine {index + 1}</h3>
                        {medications.length > 1 && (
                          <button
                            type="button"
                            onClick={() => setMedications((current) => (
                              current.filter((_, medicationIndex) => medicationIndex !== index)
                            ))}
                            className="text-sm text-red-700"
                          >
                            Remove
                          </button>
                        )}
                      </div>
                      <label className="mb-1 block text-sm font-medium text-gray-700">
                        Drug label
                      </label>
                      <select
                        value={medication.drug_name}
                        onChange={(event) => updateMedication(index, 'drug_name', event.target.value)}
                        className="input mb-3"
                        required
                      >
                        <option value="">Select a supported drug</option>
                        {SUPPORTED_PRESCRIPTION_DRUGS.map((drug) => (
                          <option key={drug} value={drug}>{drug}</option>
                        ))}
                      </select>
                      <div className="grid gap-3 md:grid-cols-3">
                        <Input
                          label="Dose"
                          value={medication.dose}
                          onChange={(event) => updateMedication(index, 'dose', event.target.value)}
                          placeholder="As prescribed"
                          required
                        />
                        <Input
                          label="Frequency"
                          value={medication.frequency}
                          onChange={(event) => updateMedication(index, 'frequency', event.target.value)}
                          placeholder="e.g. once daily"
                          required
                        />
                        <Input
                          label="Duration"
                          value={medication.duration}
                          onChange={(event) => updateMedication(index, 'duration', event.target.value)}
                          placeholder="e.g. 30 days"
                          required
                        />
                      </div>
                      <Input
                        label="Directions (optional)"
                        value={medication.instructions}
                        onChange={(event) => updateMedication(index, 'instructions', event.target.value)}
                        placeholder="Additional directions for the patient"
                      />
                    </div>
                  ))}
                  {medications.length < SUPPORTED_PRESCRIPTION_DRUGS.length && (
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={() => setMedications((current) => [...current, emptyMedication()])}
                    >
                      Add another drug
                    </Button>
                  )}
                  <label className="block text-sm font-medium text-gray-700">
                    Prescription notes (optional)
                    <textarea
                      value={prescriptionNotes}
                      onChange={(event) => setPrescriptionNotes(event.target.value)}
                      maxLength={2000}
                      rows={3}
                      className="input mt-1"
                    />
                  </label>
                  {prescriptionError && (
                    <p className="text-sm text-red-700" role="alert">{prescriptionError}</p>
                  )}
                  <div className="flex gap-2">
                    <Button type="submit">
                      Submit prescription
                    </Button>
                    <Button
                      type="button"
                      variant="secondary"
                      onClick={() => setPrescribingAppointment(null)}
                    >
                      Cancel
                    </Button>
                  </div>
                </form>
              </div>
            )}
          </Card>
        ))}
      </div>
    </div>
  );
};

export default DoctorAppointments;
