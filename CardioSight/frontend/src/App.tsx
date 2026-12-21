import { ReactNode } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import { DoctorLayout } from './components/Layout/DoctorLayout';
import { PatientLayout } from './components/Layout/PatientLayout';
import CardioGuidePage from './pages/CardioGuidePage';
import LoginPage from './pages/LoginPage';
import RegisterPage from './pages/RegisterPage';
import DoctorSetupPage from './pages/DoctorSetupPage';
import AdminDashboard from './pages/Admin/AdminDashboard';
import DoctorDashboard from './pages/Doctor/DoctorDashboard';
import InferenceHistory from './pages/Doctor/InferenceHistory';
import ModelAnalysisPage from './pages/Doctor/ModelAnalysisPage';
import DoctorAppointments from './pages/Doctor/DoctorAppointments';
import DoctorProfile from './pages/Doctor/DoctorProfile';
import PatientDashboard from './pages/Patient/PatientDashboard';
import BookAppointment from './pages/Patient/BookAppointment';
import PatientAppointments from './pages/Patient/PatientAppointments';
import PatientProfile from './pages/Patient/PatientProfile';

type AppRole = 'super_admin' | 'doctor' | 'patient';

const ProtectedRoute = ({
  children,
  role,
}: {
  children: ReactNode;
  role: AppRole;
}) => {
  const { isAuthenticated, user } = useAuth();

  if (!isAuthenticated) {
    return <Navigate to="/login" replace />;
  }

  if (user?.role !== role) {
    const home = user?.role === 'super_admin'
      ? '/admin'
      : user?.role === 'doctor'
        ? '/doctor/dashboard'
        : '/patient/dashboard';
    return <Navigate to={home} replace />;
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
          <Route path="/doctor/setup" element={<DoctorSetupPage />} />

          <Route
            path="/admin"
            element={
              <ProtectedRoute role="super_admin">
                <AdminDashboard />
              </ProtectedRoute>
            }
          />

          <Route
            path="/doctor"
            element={
              <ProtectedRoute role="doctor">
                <DoctorLayout />
              </ProtectedRoute>
            }
          >
            <Route path="dashboard" element={<DoctorDashboard />} />
            <Route path="ecg" element={<ModelAnalysisPage modelKey="ecg" />} />
            <Route path="chest-xray" element={<ModelAnalysisPage modelKey="chexnet" />} />
            <Route path="cardiac-mri" element={<ModelAnalysisPage modelKey="pulse" />} />
            <Route path="ct-calcium" element={<ModelAnalysisPage modelKey="ai-cac" />} />
            <Route path="echocardiogram" element={<ModelAnalysisPage modelKey="echonet" />} />
            <Route path="model-history" element={<InferenceHistory />} />
            <Route path="ecg/history" element={<InferenceHistory />} />
            <Route path="appointments" element={<DoctorAppointments />} />
            <Route path="profile" element={<DoctorProfile />} />
          </Route>

          <Route
            path="/patient"
            element={
              <ProtectedRoute role="patient">
                <PatientLayout />
              </ProtectedRoute>
            }
          >
            <Route path="dashboard" element={<PatientDashboard />} />
            <Route path="book" element={<BookAppointment />} />
            <Route path="appointments" element={<PatientAppointments />} />
            <Route path="profile" element={<PatientProfile />} />
            <Route path="cardioguide" element={<CardioGuidePage />} />
          </Route>
          <Route path="*" element={<Navigate to="/login" replace />} />
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  );
}

export default App;
