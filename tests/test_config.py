"""Tests for configuration management.

These tests verify that the Config class correctly loads and validates
environment variables using Pydantic settings.

NOTE: These tests use monkeypatch to clear environment variables and
model_validate to ensure test isolation from actual .env files.
"""

import os

import pytest
from pydantic import ValidationError

from research_agent_101.utils.config import Config


@pytest.fixture(autouse=True)
def clear_env_vars(monkeypatch, tmp_path):
    """Clear all Config-related environment variables and prevent .env loading."""
    # Clear environment variables
    env_vars = [
        "ANTHROPIC_API_KEY",
        "TAVILY_API_KEY",
        "SEARXNG_URL",
        "VERIFY_SSL",
        "DEFAULT_MODEL",
        "MAX_TOKENS",
        "TEMPERATURE",
        "MAX_ITERATIONS",
        "TIMEOUT_SECONDS",
    ]
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)

    # Change to a temporary directory to prevent loading actual .env file
    monkeypatch.chdir(tmp_path)


class TestConfigValidConfiguration:
    """Test Config with valid configuration values."""

    def test_config_with_all_fields(self):
        """Test that Config accepts all valid fields."""
        config = Config.model_validate({
            "ANTHROPIC_API_KEY": "sk-ant-test-key-12345",
            "TAVILY_API_KEY": "tvly-test-key-67890",
            "DEFAULT_MODEL": "claude-3-opus-20240229",
            "MAX_TOKENS": 8192,
            "TEMPERATURE": 0.5,
            "MAX_ITERATIONS": 20,
            "TIMEOUT_SECONDS": 600,
        })

        assert config.anthropic_api_key == "sk-ant-test-key-12345"
        assert config.tavily_api_key == "tvly-test-key-67890"
        assert config.default_model == "claude-3-opus-20240229"
        assert config.max_tokens == 8192
        assert config.temperature == 0.5
        assert config.max_iterations == 20
        assert config.timeout_seconds == 600

    def test_config_with_only_required_fields(self):
        """Test that Config works with only required fields."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.anthropic_api_key == "sk-ant-test-key-12345"
        assert config.tavily_api_key is None

    def test_config_string_to_int_coercion(self):
        """Test that string values are coerced to integers for integer fields."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "max_tokens": "2048",
            "max_iterations": "15",
            "timeout_seconds": "450",
        })

        assert config.max_tokens == 2048
        assert isinstance(config.max_tokens, int)
        assert config.max_iterations == 15
        assert isinstance(config.max_iterations, int)
        assert config.timeout_seconds == 450
        assert isinstance(config.timeout_seconds, int)

    def test_config_int_to_float_coercion(self):
        """Test that integer values are coerced to float for temperature."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "temperature": 1,
        })

        assert config.temperature == 1.0
        assert isinstance(config.temperature, float)


class TestConfigDefaultValues:
    """Test Config default values for optional fields."""

    def test_default_model_value(self):
        """Test that default_model has the correct default value."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.default_model == "claude-3-5-sonnet-20241022"

    def test_default_max_tokens(self):
        """Test that max_tokens has the correct default value."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.max_tokens == 4096

    def test_default_temperature(self):
        """Test that temperature has the correct default value."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.temperature == 0.7

    def test_default_max_iterations(self):
        """Test that max_iterations has the correct default value."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.max_iterations == 10

    def test_default_timeout_seconds(self):
        """Test that timeout_seconds has the correct default value."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.timeout_seconds == 300

    def test_tavily_api_key_defaults_to_none(self):
        """Test that tavily_api_key defaults to None when not provided."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert config.tavily_api_key is None


class TestConfigMissingRequiredFields:
    """Test Config behavior when required fields are missing."""

    def test_missing_anthropic_api_key_raises_error(self):
        """Test that missing ANTHROPIC_API_KEY raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({})

        # Verify the error is about the missing field
        errors = exc_info.value.errors()
        assert len(errors) > 0
        # The error location uses the alias name (ANTHROPIC_API_KEY)
        assert any("ANTHROPIC_API_KEY" in str(error["loc"]) for error in errors)
        assert any(error["type"] == "missing" for error in errors)

    def test_empty_anthropic_api_key_raises_error(self):
        """Test that empty ANTHROPIC_API_KEY raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": "",
            })

        errors = exc_info.value.errors()
        assert len(errors) > 0


class TestConfigTypeValidation:
    """Test Config type validation for numeric and string fields."""

    def test_max_tokens_must_be_integer(self):
        """Test that max_tokens must be a valid integer."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": "sk-ant-test-key-12345",
                "max_tokens": "not-a-number",
            })

        errors = exc_info.value.errors()
        assert any("max_tokens" in str(error["loc"]) for error in errors)

    def test_temperature_must_be_numeric(self):
        """Test that temperature must be a valid numeric value."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": "sk-ant-test-key-12345",
                "temperature": "not-a-number",
            })

        errors = exc_info.value.errors()
        assert any("temperature" in str(error["loc"]) for error in errors)

    def test_max_iterations_must_be_integer(self):
        """Test that max_iterations must be a valid integer."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": "sk-ant-test-key-12345",
                "max_iterations": "invalid",
            })

        errors = exc_info.value.errors()
        assert any("max_iterations" in str(error["loc"]) for error in errors)

    def test_timeout_seconds_must_be_integer(self):
        """Test that timeout_seconds must be a valid integer."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": "sk-ant-test-key-12345",
                "timeout_seconds": "not-valid",
            })

        errors = exc_info.value.errors()
        assert any("timeout_seconds" in str(error["loc"]) for error in errors)

    def test_anthropic_api_key_must_be_string(self):
        """Test that anthropic_api_key must be a string."""
        with pytest.raises(ValidationError) as exc_info:
            Config.model_validate({
                "anthropic_api_key": 12345,
            })

        errors = exc_info.value.errors()
        assert any("anthropic_api_key" in str(error["loc"]) for error in errors)


class TestConfigBoundaryValues:
    """Test Config with boundary and edge case values."""

    def test_max_tokens_zero(self):
        """Test that max_tokens can be set to zero."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "max_tokens": 0,
        })

        assert config.max_tokens == 0

    def test_temperature_zero(self):
        """Test that temperature can be set to zero."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "temperature": 0.0,
        })

        assert config.temperature == 0.0

    def test_temperature_one(self):
        """Test that temperature can be set to 1.0."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "temperature": 1.0,
        })

        assert config.temperature == 1.0

    def test_large_max_tokens_value(self):
        """Test that large max_tokens values are accepted."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "max_tokens": 100000,
        })

        assert config.max_tokens == 100000

    def test_negative_max_tokens(self):
        """Test that negative max_tokens values are accepted by Pydantic.

        Note: Without additional validators, Pydantic will accept negative values.
        This test documents current behavior - consider adding validators if
        negative values should be rejected.
        """
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "max_tokens": -100,
        })

        assert config.max_tokens == -100

    def test_very_long_api_key(self):
        """Test that very long API keys are accepted."""
        long_key = "sk-ant-" + "x" * 1000
        config = Config.model_validate({
            "anthropic_api_key": long_key,
        })

        assert config.anthropic_api_key == long_key
        assert len(config.anthropic_api_key) == len(long_key)


class TestConfigSpecialCharacters:
    """Test Config handling of special characters in values."""

    def test_api_key_with_special_characters(self):
        """Test that API keys with special characters are handled correctly."""
        special_key = "sk-ant-test_key-123!@#$%^&*()_+-={}[]|:;<>?,./"
        config = Config.model_validate({
            "anthropic_api_key": special_key,
        })

        assert config.anthropic_api_key == special_key

    def test_model_name_with_hyphens_and_numbers(self):
        """Test that model names with hyphens and numbers work correctly."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "default_model": "claude-3-5-sonnet-20241022",
        })

        assert config.default_model == "claude-3-5-sonnet-20241022"

    def test_tavily_api_key_with_special_characters(self):
        """Test that tavily_api_key with special characters is handled correctly."""
        special_key = "tvly-dev-" + "abc123" + "_special-chars"
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "tavily_api_key": special_key,
        })

        assert config.tavily_api_key == special_key


class TestConfigFieldAliases:
    """Test that Config properly handles field aliases (environment variable names)."""

    def test_anthropic_api_key_field_name(self):
        """Test that the field can be accessed as anthropic_api_key."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert hasattr(config, "anthropic_api_key")
        assert config.anthropic_api_key == "sk-ant-test-key-12345"

    def test_tavily_api_key_field_name(self):
        """Test that the field can be accessed as tavily_api_key."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
            "tavily_api_key": "tvly-test-key-67890",
        })

        assert hasattr(config, "tavily_api_key")
        assert config.tavily_api_key == "tvly-test-key-67890"

    def test_all_configuration_fields_accessible(self):
        """Test that all expected configuration fields are accessible."""
        config = Config.model_validate({
            "anthropic_api_key": "sk-ant-test-key-12345",
        })

        assert hasattr(config, "anthropic_api_key")
        assert hasattr(config, "tavily_api_key")
        assert hasattr(config, "default_model")
        assert hasattr(config, "max_tokens")
        assert hasattr(config, "temperature")
        assert hasattr(config, "max_iterations")
        assert hasattr(config, "timeout_seconds")


def test_legacy_tls_disabled(monkeypatch):
    monkeypatch.setenv("VERIFY_SSL", "false")
    with pytest.raises(ValidationError, match="TLS"):
        Config(ANTHROPIC_API_KEY="test")


def test_search_endpoint(monkeypatch):
    assert Config(ANTHROPIC_API_KEY="test").searxng_url is None
    monkeypatch.setenv("SEARXNG_URL", "https://search.example/base/")
    assert Config(ANTHROPIC_API_KEY="test").searxng_url == "https://search.example/base"
    monkeypatch.setenv("SEARXNG_URL", "http://search.example")
    with pytest.raises(ValidationError):
        Config(ANTHROPIC_API_KEY="test")
