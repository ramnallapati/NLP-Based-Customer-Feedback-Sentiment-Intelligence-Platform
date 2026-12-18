
from src.core.config import Settings


def test_default_application_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.APP_NAME == "NLP Customer Feedback Intelligence"
    assert settings.APP_VERSION == "1.0.0"
    assert settings.APP_ENV == "development"


def test_api_prefix() -> None:
    settings = Settings(
        _env_file=None,
        API_V1_PREFIX="/api/v2/",
    )

    assert settings.API_V1_PREFIX == "/api/v2"


def test_database_pool_configuration() -> None:
    settings = Settings(
        _env_file=None,
        DB_POOL_SIZE=10,
        DB_MAX_OVERFLOW=20,
    )

    assert settings.DB_POOL_SIZE == 10
    assert settings.DB_MAX_OVERFLOW == 20


def test_production_environment_property() -> None:
    settings = Settings(
        _env_file=None,
        APP_ENV="production",
    )

    assert settings.is_production is True
