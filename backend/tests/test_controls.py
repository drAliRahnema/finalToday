"""Tests for diagnostic controls synced with myTest (neutral mean embedding)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from app.engine.controls import mean_embedding_control, neutral_embedding_audit
from app.engine.oracle import generate_ref, oracle_importance
from tests.test_engine_unit import _tiny_model


@torch.no_grad()
def test_neutral_mean_embedding_control_on_tiny_model() -> None:
    model = _tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    y, m_eff = generate_ref(model, ids, 3, eos_ids=[])
    result = mean_embedding_control(model, ids, y, m_eff, sink=2, batch_units=3)
    assert result.imp.shape == (10,) and result.diffs.shape == (10, m_eff)
    assert result.start_index == 2 and result.m_eff == m_eff
    assert result.imp[:2].tolist() == [0.0, 0.0]
    assert np.isfinite(result.diffs).all() and (result.imp >= 0).all()
    again = mean_embedding_control(model, ids, y, m_eff, sink=2, batch_units=3)
    np.testing.assert_array_equal(result.imp, again.imp)

    oracle = oracle_importance(model, ids, y, m_eff, mode="remove_gap", batch_units=4).imp
    audit = neutral_embedding_audit(model, ids, y, m_eff, sink=2, batch_units=4, oracle_imp=oracle)
    assert audit["non_sink_count"] == 8
    assert audit["sum_ratio_mean_to_remove"] >= 0.0
    assert audit["spearman_remove_vs_mean_emb"] is None or -1.0 <= audit["spearman_remove_vs_mean_emb"] <= 1.0


def test_mean_embedding_control_rejects_ple_models() -> None:
    class PleModel:
        ple_width = 4

    class AnyModel:  # not reached: PLE guard runs before _embed lookup
        pass

    ids = torch.tensor([[1, 2, 3, 4]])
    y = torch.tensor([[5]])
    with pytest.raises(NotImplementedError):
        mean_embedding_control(PleModel(), ids, y, 1, sink=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        mean_embedding_control(AnyModel(), ids, y, 0, sink=0)  # type: ignore[arg-type]
