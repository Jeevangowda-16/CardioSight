import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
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
        <div className="mb-4 flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-xl font-semibold">Analysis workspace</h2>
            <p className="mt-1 text-sm text-gray-600">Open all five model analysis workflows from one place.</p>
          </div>
          <Link to="/doctor/model-history" className="text-sm font-medium text-primary-700 hover:underline">
            View results history
          </Link>
        </div>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {[
            { label: 'ECG Analysis', description: 'Six-condition, 12-lead classifier', path: '/doctor/ecg' },
            { label: 'Chest X-ray', description: 'Fourteen-label CheXNet results', path: '/doctor/chest-xray' },
            { label: 'Cardiac MRI', description: 'Five-fold full-volume segmentation', path: '/doctor/cardiac-mri' },
            { label: 'CT Calcium', description: 'Full-study DICOM segmentation', path: '/doctor/ct-calcium' },
            { label: 'Echocardiogram', description: 'Video EF and LV segmentation', path: '/doctor/echocardiogram' },
          ].map((item) => (
            <Link
              key={item.path}
              to={item.path}
              className="rounded-lg border border-gray-200 p-4 transition-colors hover:border-primary-300 hover:bg-primary-50"
            >
              <h3 className="font-medium text-gray-900">{item.label}</h3>
              <p className="mt-1 text-sm text-gray-600">{item.description}</p>
            </Link>
          ))}
        </div>
      </Card>
    </div>
  );
};

export default DoctorDashboard;
