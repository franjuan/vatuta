"""Shared test settings for hermetic execution."""

import os

# Keep LiteLLM from downloading the model cost map during test collection.
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
