import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.provider_config import resolve_provider


class ProviderConfigTest(unittest.TestCase):
    def _write_config(self, directory):
        path = Path(directory) / "providers.json"
        path.write_text(
            json.dumps(
                {
                    "active_provider": "alpha",
                    "providers": {
                        "alpha": {
                            "api_url": "https://alpha.example/v1/chat/completions",
                            "api_key": "stored-secret",
                            "api_key_env": "",
                            "model": "alpha-model",
                        },
                        "beta": {
                            "api_url": "https://beta.example/v1/chat/completions",
                            "api_key": "",
                            "api_key_env": "BETA_TEST_KEY",
                            "model": "beta-model",
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_active_profile_and_public_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = resolve_provider(config_path=str(self._write_config(directory)))
        self.assertEqual("alpha", settings.name)
        self.assertEqual("alpha-model", settings.model)
        self.assertEqual("stored-secret", settings.api_key)
        self.assertNotIn("api_key", settings.public_dict())

    def test_named_profile_reads_its_environment_key(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"BETA_TEST_KEY": "environment-secret"}, clear=False
        ):
            settings = resolve_provider(
                provider="beta", config_path=str(self._write_config(directory))
            )
        self.assertEqual("beta-model", settings.model)
        self.assertEqual("environment-secret", settings.api_key)

    def test_cli_values_override_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = resolve_provider(
                config_path=str(self._write_config(directory)),
                model_override="override-model",
                api_key_override="override-secret",
            )
        self.assertEqual("override-model", settings.model)
        self.assertEqual("override-secret", settings.api_key)

    def test_unknown_profile_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Available: alpha, beta"):
                resolve_provider(
                    provider="missing", config_path=str(self._write_config(directory))
                )


if __name__ == "__main__":
    unittest.main()

