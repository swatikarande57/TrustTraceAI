"""Application configuration powered by Pydantic Settings."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import quote_plus

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve repository root (TrustTraceAI/) and backend directory (TrustTraceAI/backend/)
BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Centralized, environment-driven settings for the TrustTraceAI backend."""

    model_config = SettingsConfigDict(
        env_file=(
            str(PROJECT_ROOT / ".env"),
            str(BACKEND_DIR / ".env"),
            ".env",
        ),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- Application Metadata ---
    APP_NAME: str = "TrustTraceAI"
    APP_VERSION: str = "1.0.0"
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # --- API Server Configuration ---
    API_V1_PREFIX: str = "/api/v1"
    API_HOST: str = "127.0.0.1"
    API_PORT: int = Field(default=8000, ge=1, le=65535)
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:8501",
            "http://127.0.0.1:8501",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    # --- MySQL 8 Database Configuration ---
    MYSQL_HOST: str = "localhost"
    MYSQL_PORT: int = Field(default=3306, ge=1, le=65535)
    MYSQL_DATABASE: str = "trusttraceai_db"
    MYSQL_USER: str = "trusttrace_user"
    MYSQL_PASSWORD: SecretStr = SecretStr("")
    MYSQL_POOL_SIZE: int = Field(default=10, ge=1, le=100)
    MYSQL_MAX_OVERFLOW: int = Field(default=20, ge=0, le=100)
    MYSQL_POOL_RECYCLE: int = Field(default=3600, ge=60)

    # --- Machine Learning & Risk Classification ---
    ACTIVE_MODEL_VERSION: str = "v3.0-production"
    MODEL_ARTIFACT_PATH: str = "models/version_3/model.joblib"
    PREPROCESSOR_ARTIFACT_PATH: str = "models/version_3/preprocessor.joblib"
    DEFAULT_DECISION_THRESHOLD: float = Field(default=0.30, gt=0.0, lt=1.0)
    LOW_RISK_THRESHOLD: float = Field(default=0.30, gt=0.0, lt=1.0)
    MEDIUM_RISK_THRESHOLD: float = Field(default=0.60, gt=0.0, lt=1.0)
    HIGH_RISK_THRESHOLD: float = Field(default=0.85, gt=0.0, lt=1.0)

    # --- Monitoring & Drift Thresholds ---
    DRIFT_REFERENCE_DATASET_PATH: str = "datasets/processed/reference.csv"
    DRIFT_PSI_THRESHOLD: float = Field(default=0.20, gt=0.0)
    PERFORMANCE_ALERT_MIN_RECALL: float = Field(default=0.80, ge=0.0, le=1.0)
    PERFORMANCE_ALERT_MAX_FPR: float = Field(default=0.05, ge=0.0, le=1.0)

    # --- Optional API Key Protection ---
    API_KEY_ENABLED: bool = False
    API_KEY: SecretStr = SecretStr("")

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> list[str]:
        """Support either JSON array strings or comma-separated origin strings."""
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [origin.strip() for origin in raw.split(",") if origin.strip()]
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        raise ValueError("CORS_ORIGINS must be a list or comma-separated string.")

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def normalize_log_level(cls, value: object) -> str:
        """Normalize log level to uppercase."""
        if isinstance(value, str):
            return value.strip().upper()
        return str(value)

    @model_validator(mode="after")
    def validate_risk_thresholds(self) -> "Settings":
        """Ensure risk thresholds are strictly ordered: LOW < MEDIUM < HIGH."""
        if not (self.LOW_RISK_THRESHOLD < self.MEDIUM_RISK_THRESHOLD < self.HIGH_RISK_THRESHOLD):
            raise ValueError(
                "Risk thresholds must satisfy: "
                "LOW_RISK_THRESHOLD < MEDIUM_RISK_THRESHOLD < HIGH_RISK_THRESHOLD."
            )
        return self

    @property
    def sqlalchemy_database_url(self) -> str:
        """Construct the SQLAlchemy PyMySQL connection URL safely without logging secrets."""
        encoded_user = quote_plus(self.MYSQL_USER)
        encoded_password = quote_plus(self.MYSQL_PASSWORD.get_secret_value())
        return (
            f"mysql+pymysql://{encoded_user}:{encoded_password}"
            f"@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
            "?charset=utf8mb4"
        )

    def resolve_project_path(self, relative_or_absolute: str) -> Path:
        """Resolve a configured artifact or dataset path relative to PROJECT_ROOT."""
        path = Path(relative_or_absolute)
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance for dependency injection and module use."""
    return Settings()

