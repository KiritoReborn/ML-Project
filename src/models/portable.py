"""Load saved models on machines without the GPU they were trained on."""
from __future__ import annotations

from unittest.mock import patch

import joblib
from xgboost import Booster

# the pinned XGBoost version stores the trees under a length-prefixed UBJSON key
_MODEL_KEY = b"\x00\x00\x00\x05Model"


def load(path):
    """joblib.load that rebuilds XGBoost boosters from their model JSON on the CPU.

    A booster pickled after CUDA training also carries GPU state, which a CPU-only machine can fail to
    restore before any device setting applies. Other objects load unchanged.
    """
    original = Booster.__setstate__

    def restore(booster, state):
        raw = state.get("handle")
        if not raw:
            return original(booster, state)
        raw = bytes(raw)
        start = raw.find(_MODEL_KEY, 26)
        if start == -1 or raw[start + len(_MODEL_KEY):start + len(_MODEL_KEY) + 1] != b"{":
            return original(booster, state)
        restored = Booster()
        restored.load_model(bytearray(raw[start + len(_MODEL_KEY):-1]))
        restored.set_param({"device": "cpu"})
        booster.__dict__.update(state, handle=restored.handle)
        restored.handle = None

    with patch.object(Booster, "__setstate__", restore):
        return joblib.load(path)
