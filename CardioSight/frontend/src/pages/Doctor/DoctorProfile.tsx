import React from 'react';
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
