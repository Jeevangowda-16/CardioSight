import logging

from sqlalchemy import inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.database.db import Base, SessionLocal, engine
from app.models import Hospital, User, UserRole

DEMO_DOCTOR_WORKING_DAYS = "Monday,Tuesday,Wednesday,Thursday,Friday"
LEGACY_DEMO_DOCTOR_EMAILS = (
    "doctor.demo@example.com",
    "demo.doctor@example.com",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def migrate_user_security_columns() -> bool:
    """Add security fields to databases created before account provisioning."""
    inspector = inspect(engine)
    if "users" not in inspector.get_table_names():
        return False

    existing_columns = {column["name"] for column in inspector.get_columns("users")}
    migrations = {
        "is_active": "BOOLEAN NOT NULL DEFAULT 1",
        "must_change_password": "BOOLEAN NOT NULL DEFAULT 0",
        "token_version": "INTEGER NOT NULL DEFAULT 0",
    }

    columns_added = False
    with engine.begin() as connection:
        for column_name, definition in migrations.items():
            if column_name not in existing_columns:
                connection.exec_driver_sql(
                    f"ALTER TABLE users ADD COLUMN {column_name} {definition}"
                )
                columns_added = True
    return columns_added


def migrate_prescription_columns(database_engine: Engine = engine) -> bool:
    """Add prescription fields required by the normalized medication workflow."""
    inspector = inspect(database_engine)
    if "prescriptions" not in inspector.get_table_names():
        return False

    existing_columns = {
        column["name"] for column in inspector.get_columns("prescriptions")
    }
    migrations = {
        "status": "VARCHAR(16) NOT NULL DEFAULT 'prescribed'",
        "medications_json": "TEXT NOT NULL DEFAULT '[]'",
        "notes": "TEXT",
        "patient_context_json": "TEXT NOT NULL DEFAULT '{}'",
    }

    columns_added = False
    with database_engine.begin() as connection:
        for column_name, definition in migrations.items():
            if column_name not in existing_columns:
                connection.exec_driver_sql(
                    f"ALTER TABLE prescriptions ADD COLUMN {column_name} {definition}"
                )
                columns_added = True
    return columns_added


def init_database() -> None:
    """Create missing tables and apply safe, additive schema updates."""
    logger.info("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    migrated_existing_users = migrate_user_security_columns()
    migrated_prescriptions = migrate_prescription_columns()
    if migrated_prescriptions:
        logger.info("Added prescription workflow columns to the existing database.")

    db: Session = SessionLocal()
    try:
        hospital = (
            db.query(Hospital)
            .filter(Hospital.name == "CardioSight Medical Centre")
            .first()
        )
        if hospital is None:
            hospital = Hospital(
                name="CardioSight Medical Centre",
                address="Whitefield Main Road, Whitefield",
                city="Bengaluru, Karnataka, India",
                description=(
                    "A multispecialty medical centre demonstrating cardiac "
                    "decision-support and care-coordination workflows."
                ),
            )
            db.add(hospital)
            db.flush()

        legacy_demo_emails = [
            "ananya.doctor@cardiosight.demo",
            "vikram.doctor@cardiosight.demo",
            "meera.doctor@cardiosight.demo",
            "arjun.doctor@cardiosight.demo",
            "patient@cardiosight.demo",
        ]
        if migrated_existing_users:
            db.query(User).filter(User.email.in_(legacy_demo_emails)).update(
                {
                    User.is_active: False,
                    User.token_version: User.token_version + 1,
                },
                synchronize_session=False,
            )

        for email in LEGACY_DEMO_DOCTOR_EMAILS:
            doctor = (
                db.query(User)
                .filter(User.email == email, User.role == UserRole.DOCTOR)
                .first()
            )
            if doctor and doctor.doctor_profile:
                doctor.doctor_profile.hospital_id = hospital.id
                doctor.doctor_profile.working_days = DEMO_DOCTOR_WORKING_DAYS
        db.commit()
        logger.info("Database initialization completed.")
    except Exception:
        db.rollback()
        logger.exception("Database initialization failed.")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    init_database()
