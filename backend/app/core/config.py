from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_DEVELOPMENT_SECRET = "development-only-change-this-secret-before-deploying"


class Settings(BaseSettings):
    app_name: str = "Chrissy AI API"
    app_env: str = "development"
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    database_url: str = "sqlite:///./chrissy_ai.db"
    jwt_secret_key: str = _DEVELOPMENT_SECRET
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    private_ai_mode: bool = True
    chrissy_model_path: str = "../models/chrissy-small"
    chrissy_max_new_tokens: int = 256
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_timeout_seconds: float = 30.0

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def validate_runtime_security(self) -> "Settings":
        self.app_env = self.app_env.strip().lower()
        if self.access_token_expire_minutes < 1 or self.access_token_expire_minutes > 10080:
            raise ValueError("ACCESS_TOKEN_EXPIRE_MINUTES must be between 1 and 10080")
        if self.chrissy_max_new_tokens < 1 or self.chrissy_max_new_tokens > 8192:
            raise ValueError("CHRISSY_MAX_NEW_TOKENS must be between 1 and 8192")
        if self.embedding_timeout_seconds <= 0 or self.embedding_timeout_seconds > 300:
            raise ValueError("EMBEDDING_TIMEOUT_SECONDS must be greater than 0 and at most 300")
        if self.jwt_algorithm not in {"HS256", "HS384", "HS512"}:
            raise ValueError("JWT_ALGORITHM must be one of HS256, HS384, or HS512")

        if self.app_env in {"production", "prod"}:
            if self.jwt_secret_key == _DEVELOPMENT_SECRET or len(self.jwt_secret_key) < 32:
                raise ValueError("Production requires a unique JWT_SECRET_KEY of at least 32 characters")
            if "*" in self.allowed_origins:
                raise ValueError("Production CORS_ORIGINS must list explicit trusted origins")
        return self

    @property
    def allowed_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
