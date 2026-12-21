import React, { useEffect, useState } from 'react';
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
