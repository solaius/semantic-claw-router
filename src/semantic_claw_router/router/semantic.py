"""Semantic embedding classifier — fallback for ambiguous fast-path requests.

Uses sentence-transformers (local) or a remote embedding API (Ollama, OpenAI)
to embed requests and compare against pre-defined anchor prompts for each
complexity tier via cosine similarity.

Local mode:
    Model: all-MiniLM-L6-v2 (22M params, ~5-20 ms inference on CPU)
    Requires: ``pip install semantic-claw-router[semantic]``

Remote mode:
    Delegates embedding to an external API endpoint (Ollama, OpenAI-compatible).
    Requires: ``pip install semantic-claw-router[remote]``
    Set ``embedding_endpoint`` in config to enable.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import httpx

from .types import ClassificationResult, ComplexityTier, ParsedRequest

if TYPE_CHECKING:
    import numpy as np

    from ..config import SemanticClassifierConfig

logger = logging.getLogger(__name__)


class _SemanticClassifierSingleton:
    """Thread-safe lazy singleton for the embedding model and anchor cache.

    The model (or HTTP client) is initialized exactly once on the first call.
    Anchor prompts are embedded at that time and cached for the lifetime
    of the process.
    """

    _instance: _SemanticClassifierSingleton | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model = None  # SentenceTransformer (local mode only)
        self._http_client: httpx.Client | None = None  # Remote mode only
        self._anchor_embeddings: dict[ComplexityTier, np.ndarray] | None = None
        self._config: SemanticClassifierConfig | None = None

    @classmethod
    def get_instance(cls, config: SemanticClassifierConfig) -> _SemanticClassifierSingleton:
        """Return the singleton, initializing on first call."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    inst = cls()
                    inst._initialize(config)
                    cls._instance = inst
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing only)."""
        with cls._lock:
            if cls._instance is not None and cls._instance._http_client is not None:
                cls._instance._http_client.close()
            cls._instance = None

    # ── Initialization ──────────────────────────────────────────────

    def _initialize(self, config: SemanticClassifierConfig) -> None:
        """Load the embedding backend and pre-compute anchor embeddings."""
        import numpy as np

        self._config = config

        if config.embedding_endpoint:
            self._initialize_remote(config, np)
        else:
            self._initialize_local(config)

    def _initialize_local(self, config: SemanticClassifierConfig) -> None:
        """Load sentence-transformers model and embed anchors locally."""
        from sentence_transformers import SentenceTransformer

        logger.info("Loading semantic classifier model: %s", config.model_name)
        self._model = SentenceTransformer(config.model_name)

        self._anchor_embeddings = {}
        for tier in ComplexityTier:
            anchor_texts = config.anchors.get(tier.value, [])
            if anchor_texts:
                embeddings = self._model.encode(
                    anchor_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                self._anchor_embeddings[tier] = embeddings

        total_anchors = sum(len(v) for v in self._anchor_embeddings.values())
        logger.info(
            "Semantic classifier ready: %d tiers, %d total anchors",
            len(self._anchor_embeddings),
            total_anchors,
        )

    def _initialize_remote(self, config: SemanticClassifierConfig, np) -> None:
        """Set up HTTP client and embed anchors via remote endpoint."""
        if config.embedding_api_format not in ("ollama", "openai"):
            raise ValueError(
                f"Unsupported embedding_api_format: {config.embedding_api_format!r}. "
                f"Supported: 'ollama', 'openai'"
            )

        logger.info(
            "Connecting to remote embedding endpoint: %s (format=%s, model=%s)",
            config.embedding_endpoint,
            config.embedding_api_format,
            config.model_name,
        )
        self._http_client = httpx.Client(timeout=10.0)

        self._anchor_embeddings = {}
        for tier in ComplexityTier:
            anchor_texts = config.anchors.get(tier.value, [])
            if anchor_texts:
                raw = self._remote_embed(anchor_texts)
                embeddings = np.array(raw, dtype=np.float32)
                # L2-normalize
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms = np.where(norms == 0, 1, norms)
                embeddings = embeddings / norms
                self._anchor_embeddings[tier] = embeddings

        total_anchors = sum(len(v) for v in self._anchor_embeddings.values())
        logger.info(
            "Semantic classifier ready (remote): %d tiers, %d total anchors",
            len(self._anchor_embeddings),
            total_anchors,
        )

    def _remote_embed(self, texts: list[str]) -> list[list[float]]:
        """Call the remote embedding API and return raw embedding vectors."""
        config = self._config
        if config.embedding_api_format == "ollama":
            url = f"{config.embedding_endpoint}/api/embed"
            payload = {"model": config.model_name, "input": texts}
            resp = self._http_client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()["embeddings"]
        else:  # openai
            url = f"{config.embedding_endpoint}/v1/embeddings"
            payload = {"model": config.model_name, "input": texts}
            resp = self._http_client.post(url, json=payload)
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda d: d["index"])
            return [d["embedding"] for d in data]

    # ── Classification ──────────────────────────────────────────────

    def classify(self, request: ParsedRequest) -> ClassificationResult:
        """Classify a request by embedding similarity to tier anchors.

        Algorithm:
        1. Embed the user's message text.
        2. Compute cosine similarity to every anchor embedding.
        3. For each tier, average the top-k similarities.
        4. Select the tier with the highest average score.
        5. Derive confidence from the margin between best and runner-up.
        """
        import numpy as np

        text = request.user_messages_text
        if not text.strip():
            return ClassificationResult(
                tier=ComplexityTier.SIMPLE,
                confidence=0.5,
                scores={},
                dominant_dimension="semantic_fallback",
            )

        # Embed the request
        if self._http_client is not None:
            raw = self._remote_embed([text])
            query_embedding = np.array(raw[0], dtype=np.float32)
            norm = np.linalg.norm(query_embedding)
            if norm > 0:
                query_embedding = query_embedding / norm
        else:
            query_embedding = self._model.encode(
                [text],
                normalize_embeddings=True,
                show_progress_bar=False,
            )[0]

        # Compute per-tier similarity scores
        tier_scores: dict[str, float] = {}
        top_k = self._config.top_k

        for tier, anchor_embs in self._anchor_embeddings.items():
            similarities = anchor_embs @ query_embedding
            k = min(top_k, len(similarities))
            top_k_sims = np.partition(similarities, -k)[-k:]
            tier_scores[tier.value] = float(np.mean(top_k_sims))

        # Select best tier
        sorted_tiers = sorted(tier_scores.items(), key=lambda x: x[1], reverse=True)
        best_tier_name, best_score = sorted_tiers[0]
        second_score = sorted_tiers[1][1] if len(sorted_tiers) > 1 else 0.0

        margin = best_score - second_score
        confidence = min(0.5 + margin * 4.5, 0.99)
        confidence = max(confidence, 0.4)

        from .fastpath import _score_agentic

        is_agentic = _score_agentic(request) > 0.5

        return ClassificationResult(
            tier=ComplexityTier(best_tier_name),
            confidence=confidence,
            scores=tier_scores,
            is_agentic=is_agentic,
            dominant_dimension="semantic_similarity",
        )


def classify_semantic(
    request: ParsedRequest,
    config: SemanticClassifierConfig,
) -> ClassificationResult | None:
    """Run the semantic embedding classifier.

    Returns a ``ClassificationResult``, or ``None`` if:
    - the semantic classifier is disabled in config,
    - the required dependencies are not installed, or
    - an unexpected error occurs (logged as a warning).

    When ``None`` is returned the caller should fall back to the
    heuristic re-scoring approach.
    """
    if not config.enabled:
        return None

    try:
        instance = _SemanticClassifierSingleton.get_instance(config)
        return instance.classify(request)
    except ImportError:
        logger.warning(
            "Required dependencies not installed; falling back to heuristic classifier. "
            "Install with: pip install semantic-claw-router[semantic] (local) "
            "or pip install semantic-claw-router[remote] (remote endpoint)"
        )
        return None
    except Exception:
        logger.exception("Semantic classifier failed; falling back to heuristic")
        return None
