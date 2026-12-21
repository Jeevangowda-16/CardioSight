import argparse
from getpass import getpass

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy.orm import Session

from app.auth.security import get_password_hash
from app.database.db import SessionLocal
from app.init_db import init_database
from app.models import User, UserRole


def create_super_admin(email: str) -> None:
    init_database()
    try:
        normalized_email = str(TypeAdapter(EmailStr).validate_python(email)).lower()
    except ValidationError as error:
        raise SystemExit("Enter a valid email address.") from error

    password = getpass("Super Admin password (12-72 UTF-8 bytes): ")
    confirmation = getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    if len(password) < 12 or len(password.encode("utf-8")) > 72:
        raise SystemExit("Password must be 12-72 UTF-8 bytes.")

    db: Session = SessionLocal()
    try:
        if db.query(User).filter(User.email == normalized_email).first():
            raise SystemExit("An account already exists for that email.")
        admin = User(
            full_name="CardioSight Super Admin",
            email=normalized_email,
            password_hash=get_password_hash(password),
            role=UserRole.SUPER_ADMIN,
            is_active=True,
        )
        db.add(admin)
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()

    print(f"Super Admin account created for {normalized_email}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create the initial CardioSight Super Admin account."
    )
    parser.add_argument("--email", required=True, help="Super Admin email address")
    args = parser.parse_args()
    create_super_admin(args.email)


if __name__ == "__main__":
    main()
