# =============================================================================
# config.py — TechVest Recruitment Agent | Refactored
# =============================================================================
# FIXES APPLIED:
#
# [FIX-C1] OPENROUTER_API_KEY was never read — both sides of the `or` were
#   reading GOOGLE_API_KEY. Now each key is read from its correct env var.
#
# [FIX-C2] Settings() was instantiated at module load time, causing an
#   ImportError cascade if the .env file was missing. It is now instantiated
#   lazily inside get_settings() on first call, so import never crashes.
#
# [FIX-C3] Error message repeated "GOOGLE_API_KEY or GOOGLE_API_KEY" (typo).
#   Now correctly references both distinct key names.
# =============================================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env relative to this file so it works regardless of working directory.
env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=env_path)


class Settings:
    def __init__(self):
        # [FIX-C1] Read each key from its own distinct environment variable.
        self.google_api_key = os.getenv("GOOGLE_API_KEY")
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY")  # was never read before

        # At least one provider key must be present for the agent to function.
        # [FIX-C3] Error message now correctly names both distinct variables.
        if not self.google_api_key and not self.openrouter_api_key:
            raise ValueError(
                "API Key Missing! Please ensure your .env file contains a valid "
                "GOOGLE_API_KEY (for direct Gemini) or OPENROUTER_API_KEY (for OpenRouter). "
                "At least one must be set."
            )

        # Warn (don't crash) if a key looks like a placeholder value.
        _placeholders = {"mock-key", "your_actual_api_key_here", "your-api-key-here", ""}
        if self.google_api_key and self.google_api_key.strip() in _placeholders:
            import warnings
            warnings.warn("GOOGLE_API_KEY appears to be a placeholder value.", stacklevel=2)
        if self.openrouter_api_key and self.openrouter_api_key.strip() in _placeholders:
            import warnings
            warnings.warn("OPENROUTER_API_KEY appears to be a placeholder value.", stacklevel=2)

        self.openai_api_base = os.getenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
        self.model_name = os.getenv("MODEL_NAME", "gemini-2.5-flash-lite")
        self.max_iterations = int(os.getenv("MAX_ITERATIONS", "15"))


# [FIX-C2] Lazy singleton — instantiated on first call, never at import time.
_settings: Settings | None = None


def get_settings() -> Settings:
    """Return the singleton Settings instance, initialising it on first call."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
