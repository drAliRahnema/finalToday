"""Fast CPU unit tests for the clean-room engine (tiny random-weight Qwen3)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from app.engine.methods import (
    METHOD_NAMES,
    capture_layers,
    eval_keep_sets_remove,
    jaccard_keep,
    k_budget,
    rank_metrics,
    run_methods_on_layers,
)
from app.engine.models_scratch import Qwen3Model
from app.engine.oracle import generate_ref, oracle_importance, reference_rows
from app.services.engine_service import oracle_kept_mask


def _tiny_model():
    torch.manual_seed(0)
    cfg = {
        "vocab_size": 64,
        "context_length": 128,
        "emb_dim": 32,
        "n_heads": 4,
        "n_layers": 2,
        "hidden_dim": 64,
        "head_dim": 8,
        "n_kv_groups": 2,
        "qk_norm": True,
        "rope_base": 10_000.0,
        "rms_eps": 1e-6,
        "tie_embeddings": True,
    }
    model = Qwen3Model(cfg, dtype=torch.float32)
    model.eval()
    return model


def test_helper_rules():
    assert k_budget(100, 0.2) == 20
    assert k_budget(10, 0.02) == 1
    imp = np.array([10.0, 9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    keep = oracle_kept_mask(imp, len(imp), 0.5, sink=2)
    assert keep[:2].all()  # sink forced
    assert keep.sum() >= 2
    # jaccard
    a = np.array([True, True, False, False])
    b = np.array([True, False, True, False])
    assert jaccard_keep(a, b) == pytest.approx(1 / 3)
    # rank metrics exclude sink tokens
    y = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    s = np.array([9.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    rm = rank_metrics(y, s, 0.25, sink=2)
    assert rm["spearman"] == -1.0
    assert rm["recall_at_k"] is not None
    # registry count is fixed by the thesis
    assert len(METHOD_NAMES) == 25


def test_oracle_remove_only_on_tiny_model():
    model = _tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    m = 4
    y, m_eff = generate_ref(model, ids, m, eos_ids=[])
    assert y.shape == (1, m)
    assert 1 <= m_eff <= m

    p_ref, logp_ref = reference_rows(model, ids, y)
    assert p_ref.shape[0] == m
    assert torch.allclose(p_ref.sum(-1), torch.ones(m), atol=1e-4)

    calls = []
    R = oracle_importance(
        model, ids, y, m_eff, mode="remove_gap", batch_units=3,
        return_p_ref=True, progress=lambda d, t: calls.append((d, t)),
    )
    assert R.diffs.shape == (10, m)
    assert R.imp.shape == (10,)
    assert np.isfinite(R.diffs).all() and (R.imp >= 0).all()
    if m_eff < m:
        assert np.all(R.diffs[:, m_eff:] == 0)
    assert calls and calls[-1][0] == 10
    # remove_compact is still a removal intervention and must also be finite
    Rc = oracle_importance(model, ids, y, m_eff, mode="remove_compact", batch_units=4)
    assert Rc.mode == "remove_compact"
    assert np.isfinite(Rc.diffs).all()
    with torch.no_grad():
        # changing the model changes the measurement (not a constant fake)
        ids2 = ids.clone()
        ids2[0, 3] = 42
        y2, me2 = generate_ref(model, ids2, m, eos_ids=[])
        R2 = oracle_importance(model, ids2, y2, me2, mode="remove_gap", batch_units=8)
    assert not np.allclose(R.imp, R2.imp)


def test_methods_pipeline_on_tiny_model():
    model = _tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
    y, m_eff = generate_ref(model, ids, 3, eos_ids=[])
    R = oracle_importance(model, ids, y, m_eff, mode="remove_gap", batch_units=6,
                          return_p_ref=True)
    layers = capture_layers(model, ids)
    assert len(layers) == 2
    att, q, k = layers[0]
    assert att.shape == (4, 12, 12)
    assert q.shape == (4, 12, 8) and k.shape == (4, 12, 8)

    names = ["full_kv", "h2o", "snapkv", "streaming_llm", "pyramidkv", "adakv"]
    progress_calls = []
    res = run_methods_on_layers(
        layers, 12, frac=0.25, sink=4, observation_window=4, names=names,
        progress=lambda d, t: progress_calls.append((d, t)),
    )
    assert set(res) == set(names)
    assert progress_calls[-1] == (2, 2)
    for nm in names:
        assert res[nm]["keep"].shape == (12,)
        assert res[nm]["budget"] == 4  # sink floor exceeds round(0.25*12)
        assert res[nm]["kept_count"] >= min(4, 12)  # sink protected
    keep_masks = [res[nm]["keep"] for nm in names]
    ev = eval_keep_sets_remove(model, ids, y, R.p_ref, m_eff, keep_masks, batch_units=4)
    assert ev["kl_remove_mean"].shape == (len(names),)
    assert np.isfinite(ev["delta_nll_remove"]).all()
    assert ev["delta_nll_remove"][0] == 0.0  # full_kv keeps everything -> zero damage
