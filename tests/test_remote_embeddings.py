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


import json
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from semantic_claw_router.router.semantic import (
    _SemanticClassifierSingleton,
    classify_semantic,
)
from semantic_claw_router.router.types import ComplexityTier, ParsedRequest, ChatMessage


def _make_request(text: str) -> ParsedRequest:
    """Helper to create a ParsedRequest with a single user message."""
    return ParsedRequest(
        model="test",
        messages=[ChatMessage(role="user", content=text)],
        tools=None,
        stream=False,
        temperature=None,
        max_tokens=None,
        top_p=None,
        raw_body={},
    )


def _fake_embeddings(texts: list[str], dim: int = 384) -> list[list[float]]:
    """Generate deterministic fake embeddings based on text length."""
    embeddings = []
    for text in texts:
        rng = np.random.RandomState(len(text) % 100)
        vec = rng.randn(dim).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        embeddings.append(vec.tolist())
    return embeddings


class TestRemoteOllamaEmbedding:
    """Test semantic classifier with remote Ollama embedding endpoint."""

    def setup_method(self):
        _SemanticClassifierSingleton.reset()

    def teardown_method(self):
        _SemanticClassifierSingleton.reset()

    def test_ollama_format_initializes_and_classifies(self):
        """Remote Ollama endpoint embeds anchors at init and classifies requests."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="all-minilm:22m",
            embedding_endpoint="http://fake-ollama:11434",
            embedding_api_format="ollama",
            top_k=3,
            anchors={
                "SIMPLE": ["What is 2+2?", "Hello"],
                "COMPLEX": ["Design a distributed system with CQRS"],
            },
        )

        call_count = 0

        def mock_post(url, json=None, **kwargs):
            nonlocal call_count
            call_count += 1
            texts = json["input"]
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "model": "all-minilm:22m",
                "embeddings": _fake_embeddings(texts),
            }
            resp.raise_for_status = MagicMock()
            return resp

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post = mock_post
            MockClient.return_value = mock_client

            result = classify_semantic(_make_request("What is 2+2?"), config)

        assert result is not None
        assert isinstance(result.tier, ComplexityTier)
        assert result.dominant_dimension == "semantic_similarity"
        # 2 calls for anchors (SIMPLE, COMPLEX) + 1 for the query
        assert call_count == 3

    def test_ollama_format_calls_correct_url(self):
        """Ollama format posts to {endpoint}/api/embed."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="all-minilm:22m",
            embedding_endpoint="http://my-ollama:11434",
            embedding_api_format="ollama",
            anchors={"SIMPLE": ["hello"]},
        )

        posted_urls = []

        def mock_post(url, json=None, **kwargs):
            posted_urls.append(url)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "embeddings": _fake_embeddings(json["input"]),
            }
            resp.raise_for_status = MagicMock()
            return resp

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post = mock_post
            MockClient.return_value = mock_client

            classify_semantic(_make_request("test"), config)

        assert all(
            url == "http://my-ollama:11434/api/embed" for url in posted_urls
        )


class TestRemoteOpenAIEmbedding:
    """Test semantic classifier with remote OpenAI-format embedding endpoint."""

    def setup_method(self):
        _SemanticClassifierSingleton.reset()

    def teardown_method(self):
        _SemanticClassifierSingleton.reset()

    def test_openai_format_initializes_and_classifies(self):
        """Remote OpenAI endpoint embeds anchors at init and classifies requests."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="text-embedding-3-small",
            embedding_endpoint="http://fake-openai:8080",
            embedding_api_format="openai",
            top_k=3,
            anchors={
                "SIMPLE": ["What is 2+2?", "Hello"],
                "COMPLEX": ["Design a distributed system with CQRS"],
            },
        )

        def mock_post(url, json=None, **kwargs):
            texts = json["input"]
            embeddings = _fake_embeddings(texts)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "data": [
                    {"embedding": emb, "index": i}
                    for i, emb in enumerate(embeddings)
                ],
                "model": "text-embedding-3-small",
            }
            resp.raise_for_status = MagicMock()
            return resp

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post = mock_post
            MockClient.return_value = mock_client

            result = classify_semantic(_make_request("What is 2+2?"), config)

        assert result is not None
        assert isinstance(result.tier, ComplexityTier)

    def test_openai_format_calls_correct_url(self):
        """OpenAI format posts to {endpoint}/v1/embeddings."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="text-embedding-3-small",
            embedding_endpoint="http://fake-openai:8080",
            embedding_api_format="openai",
            anchors={"SIMPLE": ["hello"]},
        )

        posted_urls = []

        def mock_post(url, json=None, **kwargs):
            posted_urls.append(url)
            texts = json["input"]
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {
                "data": [
                    {"embedding": emb, "index": i}
                    for i, emb in enumerate(_fake_embeddings(texts))
                ],
            }
            resp.raise_for_status = MagicMock()
            return resp

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post = mock_post
            MockClient.return_value = mock_client

            classify_semantic(_make_request("test"), config)

        assert all(
            url == "http://fake-openai:8080/v1/embeddings" for url in posted_urls
        )


class TestRemoteEmbeddingErrorHandling:
    """Test graceful degradation when remote endpoint fails."""

    def setup_method(self):
        _SemanticClassifierSingleton.reset()

    def teardown_method(self):
        _SemanticClassifierSingleton.reset()

    def test_connection_error_returns_none(self):
        """classify_semantic returns None when remote endpoint is unreachable."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="all-minilm:22m",
            embedding_endpoint="http://nonexistent:11434",
            embedding_api_format="ollama",
            anchors={"SIMPLE": ["hello"]},
        )

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.ConnectError("Connection refused")
            MockClient.return_value = mock_client

            result = classify_semantic(_make_request("test"), config)

        assert result is None

    def test_invalid_api_format_raises_valueerror(self):
        """Unsupported embedding_api_format causes classify_semantic to return None."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="test",
            embedding_endpoint="http://fake:8080",
            embedding_api_format="unsupported",
            anchors={"SIMPLE": ["hello"]},
        )

        with patch("httpx.Client") as MockClient:
            MockClient.return_value = MagicMock()

            result = classify_semantic(_make_request("test"), config)
            assert result is None

    def test_http_error_returns_none(self):
        """classify_semantic returns None when endpoint returns 500."""
        config = SemanticClassifierConfig(
            enabled=True,
            model_name="all-minilm:22m",
            embedding_endpoint="http://fake:11434",
            embedding_api_format="ollama",
            anchors={"SIMPLE": ["hello"]},
        )

        def mock_post(url, json=None, **kwargs):
            resp = MagicMock()
            resp.status_code = 500
            resp.raise_for_status.side_effect = httpx.HTTPStatusError(
                "Server Error", request=MagicMock(), response=resp,
            )
            return resp

        with patch("httpx.Client") as MockClient:
            mock_client = MagicMock()
            mock_client.post = mock_post
            MockClient.return_value = mock_client

            result = classify_semantic(_make_request("test"), config)

        assert result is None
