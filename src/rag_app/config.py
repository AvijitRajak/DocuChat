
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import SecretStr


class Settings(BaseSettings):

    # Qdrant configuration
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_collection_name: str = "docuchat"

    # Embedding configuration
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Groq configuration
    groq_api_key: SecretStr | None = None
    groq_model: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
