import pytest

from app.core.config import Settings


def test_development_settings_keep_local_defaults():
    settings = Settings(_env_file=None)
    assert settings.app_env == "development"
    assert "http://localhost:5173" in settings.allowed_origins


def test_production_rejects_default_or_short_jwt_secret():
    with pytest.raises(ValueError, match="unique JWT_SECRET_KEY"):
        Settings(_env_file=None, app_env="production")

    with pytest.raises(ValueError, match="unique JWT_SECRET_KEY"):
        Settings(_env_file=None, app_env="production", jwt_secret_key="too-short")


def test_production_rejects_wildcard_cors():
    with pytest.raises(ValueError, match="explicit trusted origins"):
        Settings(
            _env_file=None,
            app_env="production",
            jwt_secret_key="a-unique-production-secret-with-more-than-32-chars",
            cors_origins="*",
        )


def test_production_accepts_explicit_origins_and_strong_secret():
    settings = Settings(
        _env_file=None,
        app_env="production",
        jwt_secret_key="a-unique-production-secret-with-more-than-32-chars",
        cors_origins="https://chrissy.example,https://app.chrissy.example",
    )
    assert settings.allowed_origins == [
        "https://chrissy.example",
        "https://app.chrissy.example",
    ]


def test_jwt_algorithm_rejects_unsafe_or_non_hmac_algorithms():
    for algorithm in ("none", "RS256", "ES256", "HS1024", " hs256 "):
        with pytest.raises(ValueError, match="JWT_ALGORITHM"):
            Settings(_env_file=None, jwt_algorithm=algorithm)


def test_jwt_algorithm_accepts_supported_hmac_algorithms():
    for algorithm in ("HS256", "HS384", "HS512"):
        assert Settings(_env_file=None, jwt_algorithm=algorithm).jwt_algorithm == algorithm


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("access_token_expire_minutes", 0),
        ("access_token_expire_minutes", 10081),
        ("chrissy_max_new_tokens", 0),
        ("chrissy_max_new_tokens", 8193),
        ("embedding_timeout_seconds", 0),
        ("embedding_timeout_seconds", 301),
    ],
)
def test_runtime_limits_reject_unsafe_values(field, value):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **{field: value})
