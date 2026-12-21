#!/usr/bin/env python3
"""
Script to generate remaining CardioSight frontend components
Run this script from the CardioSight directory
"""

import os
from pathlib import Path

FRONTEND_DIR = Path("frontend/src")

# Component templates
COMPONENTS = {
    "components/ui/Button.tsx": '''import React from 'react';
import { cn } from '../../lib/utils';

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'outline' | 'danger';
  size?: 'sm' | 'md' | 'lg';
}

export const Button: React.FC<ButtonProps> = ({
  children,
  variant = 'primary',
  size = 'md',
  className,
  ...props
}) => {
  const baseStyles = 'font-medium rounded-lg transition-colors focus:outline-none focus:ring-2 focus:ring-offset-2';
  
  const variants = {
    primary: 'bg-primary-600 text-white hover:bg-primary-700 focus:ring-primary-500',
    secondary: 'bg-gray-200 text-gray-700 hover:bg-gray-300 focus:ring-gray-500',
    outline: 'border-2 border-primary-600 text-primary-600 hover:bg-primary-50 focus:ring-primary-500',
    danger: 'bg-red-600 text-white hover:bg-red-700 focus:ring-red-500',
  };
  
  const sizes = {
    sm: 'px-3 py-1.5 text-sm',
    md: 'px-4 py-2',
    lg: 'px-6 py-3 text-lg',
  };
  
  return (
    <button
      className={cn(baseStyles, variants[variant], sizes[size], className)}
      {...props}
    >
      {children}
    </button>
  );
};
''',

    "components/ui/Card.tsx": '''import React from 'react';
import { cn } from '../../lib/utils';

interface CardProps {
  children: React.ReactNode;
  className?: string;
}

export const Card: React.FC<CardProps> = ({ children, className }) => {
  return (
    <div className={cn('bg-white rounded-lg shadow-sm border border-gray-200 p-6', className)}>
      {children}
    </div>
  );
};
''',

    "components/ui/Input.tsx": '''import React from 'react';
import { cn } from '../../lib/utils';

interface InputProps extends React.InputHTMLAttributes<HTMLInputElement> {
  label?: string;
  error?: string;
}

export const Input = React.forwardRef<HTMLInputElement, InputProps>(
  ({ label, error, className, ...props }, ref) => {
    return (
      <div className="w-full">
        {label && (
          <label className="block text-sm font-medium text-gray-700 mb-1">
            {label}
          </label>
        )}
        <input
          ref={ref}
          className={cn(
            'w-full px-3 py-2 border rounded-lg focus:outline-none focus:ring-2 focus:ring-primary-500 focus:border-transparent',
            error ? 'border-red-500' : 'border-gray-300',
            className
          )}
          {...props}
        />
        {error && <p className="text-red-500 text-sm mt-1">{error}</p>}
      </div>
    );
  }
);
''',

    "components/Layout/DoctorLayout.tsx": '''import React from 'react';
import { Link, Outlet, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { Activity, Calendar, FileText, Home, LogOut, User } from 'lucide-react';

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
    { icon: FileText, label: 'ECG History', path: '/doctor/ecg/history' },
    { icon: Calendar, label: 'Appointments', path: '/doctor/appointments' },
    { icon: User, label: 'Profile', path: '/doctor/profile' },
  ];

  return (
    <div className="min-h-screen bg-gray-50 flex">
      <aside className="w-64 bg-primary-800 text-white flex flex-col">
        <div className="p-6 border-b border-primary-700">
          <h1 className="text-2xl font-bold">CardioSight</h1>
          <p className="text-sm text-primary-200 mt-1">Doctor Portal</p>
        </div>
        
        <nav className="flex-1 p-4">
          {navItems.map((item) => (
            <Link
              key={item.path}
              to={item.path}
              className="flex items-center gap-3 px-4 py-3 rounded-lg hover:bg-primary-700 transition-colors mb-2"
            >
              <item.icon size={20} />
              <span>{item.label}</span>
            </Link>
          ))}
        </nav>
        
        <div className="p-4 border-t border-primary-700">
          <div className="mb-3">
            <p className="text-sm font-medium">{user?.full_name}</p>
            <p className="text-xs text-primary-200">{user?.email}</p>
          </div>
          <button
            onClick={handleLogout}
            className="flex items-center gap-2 text-sm hover:text-primary-200 transition-colors"
          >
            <LogOut size={16} />
            Logout
          </button>
        </div>
      </aside>
      
      <main className="flex-1 overflow-auto">
        <Outlet />
      </main>
    </div>
  );
};
''',

    "components/Layout/PatientLayout.tsx": '''import React from 'react';
import { Link, Outlet, useNavigate } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import { Calendar, Home, LogOut, User } from 'lucide-react';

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
    { icon: User, label: 'Profile', path: '/patient/profile' },
  ];

  return (
    <div className="min-h-screen bg-gray-50 flex">
      <aside className="w-64 bg-teal-700 text-white flex flex-col">
        <div className="p-6 border-b border-teal-600">
          <h1 className="text-2xl font-bold">CardioSight</h1>
          <p className="text-sm text-teal-200 mt-1">Patient Portal</p>
        </div>
        
        <nav className="flex-1 p-4">
          {navItems.map((item) => (
            <Link
              key={item.path}
              to={item.path}
              className="flex items-center gap-3 px-4 py-3 rounded-lg hover:bg-teal-600 transition-colors mb-2"
            >
              <item.icon size={20} />
              <span>{item.label}</span>
            </Link>
          ))}
        </nav>
        
        <div className="p-4 border-t border-teal-600">
          <div className="mb-3">
            <p className="text-sm font-medium">{user?.full_name}</p>
            <p className="text-xs text-teal-200">{user?.email}</p>
          </div>
          <button
            onClick={handleLogout}
            className="flex items-center gap-2 text-sm hover:text-teal-200 transition-colors"
          >
            <LogOut size={16} />
            Logout
          </button>
        </div>
      </aside>
      
      <main className="flex-1 overflow-auto">
        <Outlet />
      </main>
    </div>
  );
};
''',

    "App.tsx": '''import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import { DoctorLayout } from './components/Layout/DoctorLayout';
import { PatientLayout } from './components/Layout/PatientLayout';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import DoctorDashboard from './pages/Doctor/DoctorDashboard';
import ECGAnalysis from './pages/Doctor/ECGAnalysis';
import ECGHistory from './pages/Doctor/ECGHistory';
import DoctorAppointments from './pages/Doctor/DoctorAppointments';
import DoctorProfile from './pages/Doctor/DoctorProfile';
import PatientDashboard from './pages/Patient/PatientDashboard';
import BookAppointment from './pages/Patient/BookAppointment';
import PatientAppointments from './pages/Patient/PatientAppointments';
import PatientProfile from './pages/Patient/PatientProfile';

const ProtectedRoute = ({ children, requireDoctor, requirePatient }: any) => {
  const { isAuthenticated, isDoctor, isPatient } = useAuth();
  
  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }
  
  if (requireDoctor && !isDoctor) {
    return <Navigate to="/patient/dashboard" replace />;
  }
  
  if (requirePatient && !isPatient) {
    return <Navigate to="/doctor/dashboard" replace />;
  }
  
  return children;
};

function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/" element={<Navigate to="/login" replace />} />
          <Route path="/login" element={<LoginPage />} />
          <Route path="/register" element={<RegisterPage />} />
          
          <Route path="/doctor" element={<ProtectedRoute requireDoctor><DoctorLayout /></ProtectedRoute>}>
            <Route path="dashboard" element={<DoctorDashboard />} />
            <Route path="ecg" element={<ECGAnalysis />} />
            <Route path="ecg/history" element={<ECGHistory />} />
            <Route path="appointments" element={<DoctorAppointments />} />
            <Route path="profile" element={<DoctorProfile />} />
          </Route>
          
          <Route path="/patient" element={<ProtectedRoute requirePatient><PatientLayout /></ProtectedRoute>}>
            <Route path="dashboard" element={<PatientDashboard />} />
            <Route path="book" element={<BookAppointment />} />
            <Route path="appointments" element={<PatientAppointments />} />
            <Route path="profile" element={<PatientProfile />} />
          </Route>
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
''',

    "main.tsx": '''import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './index.css';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
''',
}

# Create all files
def create_files():
    for file_path, content in COMPONENTS.items():
        full_path = FRONTEND_DIR / file_path
        full_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"Created: {full_path}")

if __name__ == "__main__":
    print("Generating CardioSight frontend components...")
    create_files()
    print("\nFrontend component generation complete!")
    print("\nNote: Page components (LoginPage, DashboardPages, etc.) are extensive.")
    print("The core structure is in place. You'll need to implement the page components next.")
