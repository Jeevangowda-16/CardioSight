import React from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import {
  Activity,
  Calendar,
  FileText,
  Home,
  Image,
  LogOut,
  User,
  Video,
} from 'lucide-react';

export const DoctorLayout: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  const navItems = [
    { icon: Home, label: 'Dashboard', path: '/doctor/dashboard' },
    { icon: Activity, label: 'ECG Analysis', path: '/doctor/ecg' },
    { icon: Image, label: 'Chest X-ray', path: '/doctor/chest-xray' },
    { icon: Activity, label: 'Cardiac MRI', path: '/doctor/cardiac-mri' },
    { icon: Image, label: 'CT Calcium', path: '/doctor/ct-calcium' },
    { icon: Video, label: 'Echocardiogram', path: '/doctor/echocardiogram' },
    { icon: FileText, label: 'Model History', path: '/doctor/model-history' },
    { icon: Calendar, label: 'Appointments', path: '/doctor/appointments' },
    { icon: User, label: 'Profile', path: '/doctor/profile' },
  ];

  return (
    <div className="flex min-h-screen bg-gray-50">
      <aside className="flex w-16 shrink-0 flex-col bg-primary-800 text-white md:w-64">
        <div className="border-b border-primary-700 p-3 md:p-6">
          <h1 className="text-center text-xl font-bold md:text-left md:text-2xl">
            <span className="md:hidden">CS</span>
            <span className="hidden md:inline">CardioSight</span>
          </h1>
          <p className="mt-1 hidden text-sm text-primary-200 md:block">Doctor Portal</p>
        </div>
        
        <nav className="flex-1 space-y-1 overflow-y-auto p-2 md:p-4">
          {navItems.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              end
              title={item.label}
              aria-label={item.label}
              className={({ isActive }) => `mb-1 flex items-center justify-center gap-3 rounded-lg px-2 py-3 transition-colors md:justify-start md:px-4 ${
                isActive ? 'bg-primary-700 text-white' : 'text-primary-100 hover:bg-primary-700'
              }`}
            >
              <item.icon size={20} />
              <span className="hidden md:inline">{item.label}</span>
            </NavLink>
          ))}
        </nav>
        
        <div className="border-t border-primary-700 p-2 md:p-4">
          <div className="mb-3 hidden md:block">
            <p className="text-sm font-medium">{user?.full_name}</p>
            <p className="text-xs text-primary-200">{user?.email}</p>
          </div>
          <button
            onClick={handleLogout}
            title="Logout"
            aria-label="Logout"
            className="flex w-full items-center justify-center gap-2 py-2 text-sm transition-colors hover:text-primary-200 md:justify-start"
          >
            <LogOut size={16} />
            <span className="hidden md:inline">Logout</span>
          </button>
        </div>
      </aside>
      
      <main className="min-w-0 flex-1 overflow-auto">
        <Outlet />
      </main>
    </div>
  );
};
