import React, { useEffect, useState } from 'react';
import { isAxiosError } from 'axios';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import api from '../../lib/api';
import { Doctor, TimeSlot } from '../../types';
import { useNavigate } from 'react-router-dom';

const BookAppointment: React.FC = () => {
  const [doctors, setDoctors] = useState<Doctor[]>([]);
  const [doctorsLoading, setDoctorsLoading] = useState(true);
  const [doctorsError, setDoctorsError] = useState('');
  const [selectedDoctor, setSelectedDoctor] = useState<number | null>(null);
  const [date, setDate] = useState('');
  const [slots, setSlots] = useState<TimeSlot[]>([]);
  const [slotsLoading, setSlotsLoading] = useState(false);
  const [slotsError, setSlotsError] = useState('');
  const [selectedSlot, setSelectedSlot] = useState('');
  const [reason, setReason] = useState('');
  const [loading, setLoading] = useState(false);
  const [bookingError, setBookingError] = useState('');
  const navigate = useNavigate();
  const today = new Date();
  const minimumDate = [
    today.getFullYear(),
    String(today.getMonth() + 1).padStart(2, '0'),
    String(today.getDate()).padStart(2, '0'),
  ].join('-');

  useEffect(() => {
    void fetchDoctors();
  }, []);

  useEffect(() => {
    setSlots([]);
    setSelectedSlot('');
    setSlotsError('');
    if (selectedDoctor && date) {
      void fetchSlots(selectedDoctor, date);
    }
  }, [selectedDoctor, date]);

  const fetchDoctors = async () => {
    setDoctorsLoading(true);
    setDoctorsError('');
    try {
      const response = await api.get<Doctor[]>('/doctors');
      setDoctors(response.data);
    } catch (error) {
      console.error('Failed to fetch doctors', error);
      setDoctorsError(
        isAxiosError<{ detail?: string }>(error)
          ? error.response?.data?.detail || 'Could not load doctors.'
          : 'Could not load doctors.',
      );
    } finally {
      setDoctorsLoading(false);
    }
  };

  const fetchSlots = async (doctorId: number, appointmentDate: string) => {
    setSlotsLoading(true);
    try {
      const response = await api.get<{ slots: TimeSlot[] }>(
        `/doctors/${doctorId}/availability`,
        { params: { date_str: appointmentDate } },
      );
      setSlots(response.data.slots || []);
    } catch (error) {
      console.error('Failed to fetch slots', error);
      setSlotsError(
        isAxiosError<{ detail?: string }>(error)
          ? error.response?.data?.detail || 'Could not load available times.'
          : 'Could not load available times.',
      );
    } finally {
      setSlotsLoading(false);
    }
  };

  const handleBook = async () => {
    if (!selectedDoctor || !date || !selectedSlot) {
      setBookingError('Please select a doctor, date, and available time.');
      return;
    }

    const doctor = doctors.find((item) => item.id === selectedDoctor);
    if (!doctor) {
      setBookingError('Select a doctor from the list before booking.');
      return;
    }

    setBookingError('');
    setLoading(true);
    try {
      await api.post('/appointments', {
        doctor_id: selectedDoctor,
        hospital_id: doctor.hospital_id,
        appointment_date: date,
        appointment_time: selectedSlot,
        reason,
      });
      alert('Appointment booked successfully!');
      navigate('/patient/appointments');
    } catch (error: unknown) {
      setBookingError(
        isAxiosError<{ detail?: string }>(error)
          ? error.response?.data?.detail || error.message
          : 'Booking failed. Please try again.',
      );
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
        {doctorsLoading ? (
          <p className="text-sm text-gray-600" role="status">Loading doctors…</p>
        ) : doctorsError ? (
          <p className="rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
            {doctorsError}
          </p>
        ) : doctors.length === 0 ? (
          <p className="text-sm text-gray-600">No doctors are available for booking.</p>
        ) : (
          <div className="grid gap-4">
            {doctors.map((doctor) => (
              <button
                key={doctor.id}
                type="button"
                aria-pressed={selectedDoctor === doctor.id}
                onClick={() => {
                  setSelectedDoctor(doctor.id);
                  setBookingError('');
                }}
                className={`w-full rounded-lg border-2 p-4 text-left transition-colors ${
                selectedDoctor === doctor.id ? 'border-teal-600 bg-teal-50' : 'border-gray-200 hover:border-teal-300'
                }`}
              >
                <p className="font-semibold">{doctor.full_name}</p>
                <p className="text-sm text-gray-600">{doctor.specialization}</p>
                <p className="mt-1 text-xs text-gray-500">
                  Working days: {doctor.working_days || 'Schedule not available'}
                </p>
                <p className="text-xs text-gray-500">{doctor.hospital_name}</p>
              </button>
            ))}
          </div>
        )}
      </Card>

      {selectedDoctor && (
        <Card className="mb-6">
          <h2 className="text-xl font-semibold mb-4">Select Date</h2>
          <Input
            type="date"
            value={date}
            onChange={(event) => {
              setDate(event.target.value);
              setBookingError('');
            }}
            min={minimumDate}
          />
        </Card>
      )}

      {selectedDoctor && date && (
        <Card className="mb-6">
          <h2 className="text-xl font-semibold mb-4">Select Time</h2>
          {slotsLoading ? (
            <p className="text-sm text-gray-600" role="status">Checking availability…</p>
          ) : slotsError ? (
            <p className="rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
              {slotsError}
            </p>
          ) : slots.length === 0 ? (
            <p className="rounded-lg bg-amber-50 p-4 text-sm text-amber-900">
              No times are available for this date. Check the doctor’s working days and choose another date.
            </p>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {slots.map((slot) => (
                  <button
                    key={slot.time}
                    type="button"
                    aria-pressed={selectedSlot === slot.time}
                    onClick={() => slot.available && setSelectedSlot(slot.time)}
                    disabled={!slot.available}
                    className={`rounded-lg border-2 p-3 transition-colors ${
                      !slot.available ? 'cursor-not-allowed border-gray-200 text-gray-400' :
                      selectedSlot === slot.time ? 'border-teal-600 bg-teal-50 text-teal-900' :
                      'border-gray-300 hover:border-teal-400'
                    }`}
                  >
                    {slot.time}
                  </button>
                ))}
              </div>
              {!slots.some((slot) => slot.available) && (
                <p className="mt-3 text-sm text-gray-600">
                  All times are booked. Please choose another date.
                </p>
              )}
            </>
          )}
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
      {bookingError && (
        <p className="mt-4 rounded-lg bg-red-50 p-4 text-sm text-red-800" role="alert">
          {bookingError}
        </p>
      )}
    </div>
  );
};

export default BookAppointment;
