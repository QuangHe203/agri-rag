import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from app.core.config import Settings
from app.providers.embedding import vietnamese_embedding


class ModelConfigurationTests(unittest.TestCase):
    def test_requires_embedding_and_gemini_models(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValidationError):
                Settings(_env_file=None)

    def test_reads_both_models_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "EMBEDDING_MODEL": "gemini-embedding-2z",
                "GEMINI_MODEL": "gemini-4-argon",
            },
            clear=True,
        ):
            settings = Settings(_env_file=None)

        self.assertEqual(settings.EMBEDDING_MODEL, "gemini-embedding-2z")
        self.assertEqual(settings.GEMINI_MODEL, "gemini-4-argon")

    def test_embedding_provider_uses_configured_gemini_model(self):
        calls = []

        class FakeGoogleGenerativeAIEmbeddings:
            def __init__(self, **kwargs):
                calls.append(kwargs)
                self.kwargs = kwargs

        google_genai_module = ModuleType("langchain_google_genai")
        google_genai_module.GoogleGenerativeAIEmbeddings = FakeGoogleGenerativeAIEmbeddings
        huggingface_module = ModuleType("langchain_huggingface")
        huggingface_module.HuggingFaceEmbeddings = FakeGoogleGenerativeAIEmbeddings

        with (
            patch.object(vietnamese_embedding, "_embedding_model", None),
            patch.object(
                vietnamese_embedding,
                "get_settings",
                return_value=SimpleNamespace(
                    EMBEDDING_MODEL="gemini-embedding-2z",
                    GEMINI_API_KEY="test-api-key",
                ),
            ),
            patch.dict(
                sys.modules,
                {
                    "langchain_google_genai": google_genai_module,
                    "langchain_huggingface": huggingface_module,
                },
            ),
        ):
            model = vietnamese_embedding.get_embedding_model()

        self.assertIsInstance(model, FakeGoogleGenerativeAIEmbeddings)
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            calls,
            [{"model": "gemini-embedding-2z", "google_api_key": "test-api-key"}],
        )


if __name__ == "__main__":
    unittest.main()
