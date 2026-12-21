import React, { useEffect, useState } from 'react';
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
