"""Tests for remote embedding endpoint support."""

from __future__ import annotations

import pytest

from semantic_claw_router.config import SemanticClassifierConfig


class TestSemanticClassifierConfigRemote:
    """Test that remote embedding config fields exist and have correct defaults."""

    def test_default_embedding_endpoint_is_none(self):
        config = SemanticClassifierConfig()
        assert config.embedding_endpoint is None

    def test_default_embedding_api_format_is_ollama(self):
        config = SemanticClassifierConfig()
        assert config.embedding_api_format == "ollama"

    def test_embedding_endpoint_can_be_set(self):
        config = SemanticClassifierConfig(
            embedding_endpoint="http://ollama:11434",
        )
        assert config.embedding_endpoint == "http://ollama:11434"

    def test_embedding_api_format_can_be_openai(self):
        config = SemanticClassifierConfig(
            embedding_api_format="openai",
        )
        assert config.embedding_api_format == "openai"
