"""Tests del nucleo del pipeline: votacion, cache de componentes y modo offline.

Son tests rapidos: no descargan modelos ni hacen llamadas de red.
"""

import os
import sys

import pytest

# Anadir src al path (mismo patron que el resto de tests del repo)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

from prompt_guard import pipeline
from prompt_guard.layers.layer3_llm_judge import judge


class TestDecideVerdict:
    """Regla de votacion 2-de-3 con fail-safe."""

    def test_two_of_three_blocks(self):
        verdict, blocked_at = pipeline.decide_verdict(True, False, True)
        assert verdict == "BLOCKED"
        assert blocked_at == 1

    def test_single_detection_clean_when_all_layers_available(self):
        verdict, blocked_at = pipeline.decide_verdict(True, False, False)
        assert verdict == "CLEAN"
        assert blocked_at is None

    def test_nothing_detected_is_clean(self):
        verdict, blocked_at = pipeline.decide_verdict(False, False, False)
        assert verdict == "CLEAN"
        assert blocked_at is None

    def test_fail_safe_blocks_with_one_vote_if_layer3_unavailable(self):
        verdict, blocked_at = pipeline.decide_verdict(False, True, False, layer3_unavailable=True)
        assert verdict == "BLOCKED"
        assert blocked_at == 2

    def test_fail_safe_clean_with_no_votes_if_layer3_unavailable(self):
        verdict, blocked_at = pipeline.decide_verdict(False, False, False, layer3_unavailable=True)
        assert verdict == "CLEAN"
        assert blocked_at is None


class TestComponentCache:
    """Los componentes caros no deben reconstruirse en cada peticion."""

    def test_heuristic_filter_reuses_cached_instance(self, monkeypatch):
        sentinel = object()
        monkeypatch.setattr(pipeline, "_HEURISTIC_FILTERS", {pipeline.HEURISTIC_THRESHOLD: sentinel})

        first = pipeline._get_heuristic_filter()
        second = pipeline._get_heuristic_filter()

        assert first is sentinel
        assert second is sentinel


class TestTfidfArtifacts:
    """La Capa 1 debe apuntar a los artefactos reales del proyecto."""

    def test_tfidf_dir_points_to_data_models(self):
        from prompt_guard.layers.layer1_heuristic import filter as filter_module

        expected = os.path.join("data", "models", "tfidf")
        assert filter_module._TFIDF_DIR.endswith(expected)

    @pytest.mark.skipif(
        not os.path.exists(
            os.path.join(
                os.path.dirname(__file__), "..", "..", "data", "models", "tfidf", "model.joblib"
            )
        ),
        reason="Modelo TF-IDF no entrenado en data/models/tfidf",
    )
    def test_heuristic_filter_loads_tfidf_model(self):
        from prompt_guard.layers.layer1_heuristic.filter import HeuristicFilter

        filt = HeuristicFilter()
        assert filt._tfidf is not None


class TestJudgeOffline:
    """Sin claves la Capa 3 debe degradar sin tocar la red."""

    def test_no_keys_returns_unavailable(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.setattr(
            judge, "_call_llm_api", lambda *a, **k: pytest.fail("no debe llamar a la API")
        )

        result = judge.evaluate_prompt_security("hola", None, groq_key=None)

        assert result["unavailable"] is True
        assert result["is_good"] is None

    def test_groq_only_skips_mistral(self, monkeypatch):
        monkeypatch.setattr(
            judge, "_call_llm_api", lambda *a, **k: pytest.fail("no debe llamar a Mistral")
        )
        monkeypatch.setattr(
            judge,
            "_fallback_to_groq",
            lambda prompt, key, model: {"is_good": True, "score": 8, "evaluation": "ok"},
        )

        result = judge.evaluate_prompt_security("hola", None, groq_key="gsk-test")

        assert result["is_good"] is True
