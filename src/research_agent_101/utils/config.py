"""Configuration management for the research agent system."""

import os
from typing import Optional

from dotenv import load_dotenv
from pydantic import ConfigDict, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """Application configuration loaded from environment variables.

    This class loads configuration from environment variables. It will
    automatically load from .env file if present, but can also be
    instantiated directly with values for testing.
    """

    anthropic_api_key: str = Field(..., alias="ANTHROPIC_API_KEY")
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")
    default_model: str = Field(
        default="claude-3-5-sonnet-20241022", alias="DEFAULT_MODEL"
    )
    max_tokens: int = Field(default=4096, alias="MAX_TOKENS")
    temperature: float = Field(default=0.7, alias="TEMPERATURE")
    max_iterations: int = Field(default=10, alias="MAX_ITERATIONS")
    timeout_seconds: int = Field(default=300, alias="TIMEOUT_SECONDS")
    verify_ssl: bool = Field(default=True, alias="VERIFY_SSL")

    @field_validator("anthropic_api_key")
    @classmethod
    def validate_anthropic_api_key_not_empty(cls, v: str) -> str:
        """Validate that anthropic_api_key is not empty."""
        if not v or not v.strip():
            raise ValueError("anthropic_api_key cannot be empty")
        return v

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        populate_by_name=True,  # Allow both field names and aliases
        extra="ignore",  # Ignore extra fields during validation
    )
