import React from 'react';
import { NavLink, Outlet, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { Calendar, Home, LogOut, MessageCircle, User } from 'lucide-react';

export const PatientLayout: React.FC = () => {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  const navItems = [
    { icon: Home, label: 'Dashboard', path: '/patient/dashboard' },
    { icon: Calendar, label: 'Book Appointment', path: '/patient/book' },
    { icon: Calendar, label: 'My Appointments', path: '/patient/appointments' },
    { icon: MessageCircle, label: 'CardioGuide', path: '/patient/cardioguide' },
    { icon: User, label: 'Profile', path: '/patient/profile' },
  ];

  return (
    <div className="flex min-h-screen bg-gray-50">
      <aside className="flex w-16 shrink-0 flex-col bg-teal-700 text-white md:w-64">
        <div className="border-b border-teal-600 p-3 md:p-6">
          <h1 className="text-center text-xl font-bold md:text-left md:text-2xl">
            <span className="md:hidden">CS</span>
            <span className="hidden md:inline">CardioSight</span>
          </h1>
          <p className="mt-1 hidden text-sm text-teal-200 md:block">Patient Portal</p>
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
                isActive ? 'bg-teal-600 text-white' : 'text-teal-50 hover:bg-teal-600'
              }`}
            >
              <item.icon size={20} />
              <span className="hidden md:inline">{item.label}</span>
            </NavLink>
          ))}
        </nav>
        
        <div className="border-t border-teal-600 p-2 md:p-4">
          <div className="mb-3 hidden md:block">
            <p className="text-sm font-medium">{user?.full_name}</p>
            <p className="text-xs text-teal-200">{user?.email}</p>
          </div>
          <button
            onClick={handleLogout}
            title="Logout"
            aria-label="Logout"
            className="flex w-full items-center justify-center gap-2 py-2 text-sm transition-colors hover:text-teal-200 md:justify-start"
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
