"""
Production-level Database Configuration.
Manages SQLAlchemy engine, session maker, and declarative base.
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

SQLALCHEMY_DATABASE_URL = "sqlite:///./refinery_risk.db"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    """Dependency generator for FastAPI to yield DB sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()