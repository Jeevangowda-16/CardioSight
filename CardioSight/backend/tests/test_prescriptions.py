import asyncio
import json
import re
import unittest
from datetime import date, time, timedelta
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.responses import Response
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth.dependencies import get_current_patient
from app.database.db import Base
from app.models import (
    Appointment,
    AppointmentStatus,
    DoctorProfile,
    Hospital,
    Prescription,
    PrescriptionMedication,
    User,
    UserRole,
)
from app.routes.prescriptions import (
    create_prescription,
    download_safety_instructions,
)
from app.services.prescription_pdf import (
    _safety_point,
    build_safety_instructions_pdf,
)
from app.routes.appointments import create_appointment, update_appointment_status
from app.routes.doctors import get_doctor_availability
from app.init_db import migrate_prescription_columns
from app.schemas.appointment import AppointmentCreate, AppointmentUpdate
from app.schemas.prescription import (
    PrescriptionCreate,
    SUPPORTED_PRESCRIPTION_DRUGS,
)


class PrescriptionRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session_factory = sessionmaker(bind=self.engine)
        self.db = self.session_factory()
        hospital = Hospital(name="Demo Hospital")
        self.doctor = User(
            full_name="Demo Doctor",
            email="doctor@example.test",
            password_hash="not-used",
            role=UserRole.DOCTOR,
        )
        self.patient = User(
            full_name="Demo Patient",
            email="patient@example.test",
            password_hash="not-used",
            role=UserRole.PATIENT,
        )
        self.other_patient = User(
            full_name="Other Patient",
            email="other@example.test",
            password_hash="not-used",
            role=UserRole.PATIENT,
        )
        self.db.add_all([hospital, self.doctor, self.patient, self.other_patient])
        self.db.flush()
        self.db.add(
            DoctorProfile(
                user_id=self.doctor.id,
                hospital_id=hospital.id,
                specialization="Cardiology",
                working_days="Monday,Tuesday,Wednesday,Thursday,Friday",
            )
        )
        self.appointment = Appointment(
            patient_id=self.patient.id,
            doctor_id=self.doctor.id,
            hospital_id=hospital.id,
            appointment_date=date.today(),
            appointment_time=time(10, 0),
            status=AppointmentStatus.CONFIRMED,
        )
        self.db.add(self.appointment)
        self.db.commit()

    def tearDown(self) -> None:
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def test_scheduled_doctor_has_slots_and_patient_booking_uses_doctor_hospital(self) -> None:
        appointment_date = date.today() + timedelta(days=1)
        while appointment_date.weekday() >= 5:
            appointment_date += timedelta(days=1)

        availability = get_doctor_availability(
            self.doctor.id,
            appointment_date.isoformat(),
            self.db,
        )
        self.assertEqual(len(availability.slots), 12)
        self.assertTrue(all(slot.available for slot in availability.slots))

        booked = create_appointment(
            AppointmentCreate(
                doctor_id=self.doctor.id,
                hospital_id=999,
                appointment_date=appointment_date,
                appointment_time=time(9, 0),
            ),
            self.patient,
            self.db,
        )
        self.assertEqual(booked.patient_id, self.patient.id)
        self.assertEqual(booked.hospital_id, self.appointment.hospital_id)

        retried_booking = create_appointment(
            AppointmentCreate(
                doctor_id=self.doctor.id,
                hospital_id=999,
                appointment_date=appointment_date,
                appointment_time=time(9, 0),
            ),
            self.patient,
            self.db,
        )
        self.assertEqual(retried_booking.id, booked.id)

        confirmed = update_appointment_status(
            booked.id,
            AppointmentUpdate(status=AppointmentStatus.CONFIRMED),
            self.doctor,
            self.db,
        )
        completed = update_appointment_status(
            booked.id,
            AppointmentUpdate(status=AppointmentStatus.COMPLETED),
            self.doctor,
            self.db,
        )
        self.assertEqual(confirmed.status, AppointmentStatus.CONFIRMED)
        self.assertEqual(completed.status, AppointmentStatus.COMPLETED)
        prescription = create_prescription(
            booked.id,
            PrescriptionCreate.model_validate(
                {
                    "medications": [
                        {
                            "drug_name": "Warfarin",
                            "dose": "2 mg",
                            "frequency": "once daily",
                            "duration": "30 days",
                        }
                    ]
                }
            ),
            self.doctor,
            self.db,
        )
        self.assertEqual(prescription.appointment_id, booked.id)

    def test_existing_prescription_table_gets_notes_column(self) -> None:
        legacy_engine = create_engine("sqlite://")
        try:
            with legacy_engine.begin() as connection:
                connection.exec_driver_sql(
                    "CREATE TABLE prescriptions ("
                    "id INTEGER PRIMARY KEY, "
                    "appointment_id INTEGER NOT NULL, "
                    "doctor_id INTEGER NOT NULL, "
                    "patient_id INTEGER NOT NULL, "
                    "created_at DATETIME)"
                )

            self.assertTrue(migrate_prescription_columns(legacy_engine))
            self.assertFalse(migrate_prescription_columns(legacy_engine))
            columns = {
                column["name"]
                for column in inspect(legacy_engine).get_columns("prescriptions")
            }
            self.assertIn("notes", columns)
            self.assertIn("status", columns)
            self.assertIn("medications_json", columns)
            self.assertIn("patient_context_json", columns)
        finally:
            legacy_engine.dispose()

    def test_existing_legacy_prescription_table_accepts_new_prescription(self) -> None:
        legacy_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        legacy_tables = [
            table
            for table in Base.metadata.sorted_tables
            if table.name not in {"prescriptions", "prescription_medications"}
        ]
        Base.metadata.create_all(bind=legacy_engine, tables=legacy_tables)
        with legacy_engine.begin() as connection:
            connection.exec_driver_sql(
                "CREATE TABLE prescriptions ("
                "id INTEGER PRIMARY KEY, "
                "appointment_id INTEGER NOT NULL, "
                "doctor_id INTEGER NOT NULL, "
                "patient_id INTEGER NOT NULL, "
                "status VARCHAR(16) NOT NULL, "
                "medications_json TEXT NOT NULL, "
                "safety_notes_json TEXT, "
                "evidence_json TEXT, "
                "patient_message TEXT, "
                "pdf_data BLOB, "
                "created_at DATETIME DEFAULT CURRENT_TIMESTAMP, "
                "treated_at DATETIME)"
            )
        Base.metadata.create_all(
            bind=legacy_engine,
            tables=[Base.metadata.tables["prescription_medications"]],
        )
        self.assertTrue(migrate_prescription_columns(legacy_engine))

        legacy_session_factory = sessionmaker(bind=legacy_engine)
        db = legacy_session_factory()
        try:
            hospital = Hospital(name="Legacy Schema Hospital")
            doctor = User(
                full_name="Legacy Schema Doctor",
                email="legacy-doctor@example.test",
                password_hash="not-used",
                role=UserRole.DOCTOR,
            )
            patient = User(
                full_name="Legacy Schema Patient",
                email="legacy-patient@example.test",
                password_hash="not-used",
                role=UserRole.PATIENT,
            )
            db.add_all([hospital, doctor, patient])
            db.flush()
            db.add(
                DoctorProfile(
                    user_id=doctor.id,
                    hospital_id=hospital.id,
                    specialization="Cardiology",
                )
            )
            appointment = Appointment(
                patient_id=patient.id,
                doctor_id=doctor.id,
                hospital_id=hospital.id,
                appointment_date=date.today() + timedelta(days=1),
                appointment_time=time(10, 0),
                status=AppointmentStatus.CONFIRMED,
            )
            db.add(appointment)
            db.commit()

            prescription = create_prescription(
                appointment.id,
                PrescriptionCreate.model_validate(
                    {
                        "medications": [
                            {
                                "drug_name": "Warfarin",
                                "dose": "2 mg",
                                "frequency": "once daily",
                                "duration": "30 days",
                            }
                        ]
                    }
                ),
                doctor,
                db,
            )

            self.assertEqual(prescription.status, "prescribed")
            self.assertIn('"drug_name": "Warfarin"', prescription.medications_json)
            self.assertEqual(prescription.medications[0].drug_name, "Warfarin")
        finally:
            db.close()
            legacy_engine.dispose()

    def test_doctor_can_prescribe_only_supported_label_drugs(self) -> None:
        prescription_data = PrescriptionCreate.model_validate(
            {
                "patient_context": {
                    "age": 68,
                    "known_allergies": "Penicillin",
                    "current_medicines": "Metformin",
                    "medical_conditions": "Type 2 diabetes",
                },
                "medications": [
                    {
                        "drug_name": "warfarin",
                        "dose": "2 mg",
                        "frequency": "once daily",
                        "duration": "30 days",
                    }
                ]
            },
        )
        response = create_prescription(
            self.appointment.id,
            prescription_data,
            self.doctor,
            self.db,
        )
        self.assertEqual(
            response.medications[0].drug_name,
            "Warfarin",
        )
        self.assertEqual(response.status, "prescribed")
        self.assertIn('"drug_name": "Warfarin"', response.medications_json)
        self.assertEqual(
            json.loads(response.patient_context_json),
            {
                "age": 68,
                "known_allergies": "Penicillin",
                "current_medicines": "Metformin",
                "medical_conditions": "Type 2 diabetes",
            },
        )

        with self.assertRaises(ValueError):
            PrescriptionCreate.model_validate(
                {
                    "medications": [
                        {
                            "drug_name": "unlisted medicine",
                            "dose": "1 mg",
                            "frequency": "once daily",
                            "duration": "30 days",
                        }
                    ]
                }
            )
        medication = {
            "drug_name": "Aspirin",
            "dose": "1 tablet",
            "frequency": "once daily",
            "duration": "30 days",
        }
        with self.assertRaises(ValueError):
            PrescriptionCreate.model_validate(
                {"medications": [medication] * (len(SUPPORTED_PRESCRIPTION_DRUGS) + 1)}
            )

    def test_patient_download_is_ownership_checked_and_is_a_pdf(self) -> None:
        prescription = Prescription(
            appointment_id=self.appointment.id,
            doctor_id=self.doctor.id,
            patient_id=self.patient.id,
            medications=[
                PrescriptionMedication(
                    drug_name="Warfarin",
                    dose="2 mg",
                    frequency="once daily",
                    duration="30 days",
                )
            ],
        )
        self.db.add(prescription)
        self.db.commit()
        retrieval = {
            "items": [
                {
                    "drug_name": "Warfarin",
                    "evidence": [
                        {
                            "citation": "Warfarin label",
                            "source_section": "Warnings",
                            "text": "Retrieved safety excerpt.",
                        }
                    ],
                }
            ]
        }

        with patch(
            "app.routes.prescriptions._proxy_request",
            return_value=Response(
                content=json.dumps(retrieval),
                media_type="application/json",
            ),
        ):
            response = asyncio.run(
                download_safety_instructions(
                    self.appointment.id,
                    self.patient,
                    self.db,
                )
            )

        self.assertEqual(response.media_type, "application/pdf")
        self.assertTrue(response.body.startswith(b"%PDF"))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", response.body)), 1)

        with self.assertRaises(HTTPException) as not_owner:
            asyncio.run(
                download_safety_instructions(
                    self.appointment.id,
                    self.other_patient,
                    self.db,
                )
            )
        self.assertEqual(not_owner.exception.status_code, 404)

        with self.assertRaises(HTTPException) as doctor_forbidden:
            get_current_patient(self.doctor)
        self.assertEqual(doctor_forbidden.exception.status_code, 403)

    def test_safety_pdf_stays_on_one_page_for_all_supported_drugs(self) -> None:
        medications = [
            SimpleNamespace(
                drug_name=f"Demo medicine {index}",
                dose="A detailed dose instruction " * 8,
                frequency="A detailed frequency " * 8,
                duration="A detailed duration " * 8,
                instructions="Additional directions " * 12,
            )
            for index in range(len(SUPPORTED_PRESCRIPTION_DRUGS))
        ]
        prescription = SimpleNamespace(
            medications=medications,
            patient_context_json=json.dumps(
                {
                    "age": 68,
                    "known_allergies": "Penicillin",
                    "current_medicines": "Metformin",
                    "medical_conditions": "Type 2 diabetes",
                }
            ),
        )
        retrieval_items = [
            {
                "drug_name": medication.drug_name,
                "evidence": [
                    {
                        "source_section": "Warnings and Precautions",
                        "text": (
                            "Contact your doctor if you notice a serious problem. "
                            + ("Additional label text " * 80)
                        ),
                    }
                ],
            }
            for medication in medications
        ]

        pdf = build_safety_instructions_pdf(prescription, retrieval_items)

        self.assertTrue(pdf.startswith(b"%PDF"))
        self.assertEqual(len(re.findall(rb"/Type\s*/Page\b", pdf)), 1)

    def test_warfarin_safety_point_keeps_vitamin_k_intake_consistent(self) -> None:
        safety_point = _safety_point(
            "Warfarin",
            [
                {
                    "text": (
                        "Advise patients taking warfarin to eat a normal, balanced "
                        "diet maintaining a consistent amount of vitamin K."
                    )
                }
            ],
        )

        self.assertIn("Keep your vitamin K intake steady", safety_point)
        self.assertIn("Do not suddenly eat much more or cut it out", safety_point)


if __name__ == "__main__":
    unittest.main()
