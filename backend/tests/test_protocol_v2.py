"""Independent checks of the physical removal and cached scoring contract."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from app.engine.kv_cache import KVCache
from app.engine.methods import capture_layers, eval_keep_sets_remove, run_methods_on_layers
from app.engine.oracle import generate_ref, oracle_importance
from app.services.engine_service import oracle_kept_mask
from tests.test_engine_unit import _tiny_model


@pytest.mark.parametrize("steps", [1, 2, 4])
@torch.no_grad()
def test_all_targets_and_gapped_deletions(steps: int) -> None:
    """Use a separate uncached FP64 log-softmax calculation, including a one-step EOS."""
    model = _tiny_model()
    ids = torch.arange(1, 13).view(1, -1)
    y = torch.tensor([[42, 19, 51, 2, 9999]])  # invalid padding cannot reach the embedding
    oracle = oracle_importance(model, ids, y, steps, batch_units=3, return_p_ref=True)
    assert not oracle.diffs[:, steps:].any()
    all_pos = torch.arange(ids.size(1))

    def score(keep: torch.Tensor) -> torch.Tensor:
        pos = torch.cat((keep, torch.arange(ids.size(1), ids.size(1) + steps - 1)))
        seq = torch.cat((ids[:, keep], y[:, :steps - 1]), dim=1)
        output = model(seq, position_ids=pos[None])["logits"]
        return output[0, -steps:].double().log_softmax(-1)

    p = score(all_pos)
    for i in all_pos:
        q = score(all_pos[all_pos != i])
        expected = (p.exp() * (p - q)).sum(-1)
        np.testing.assert_allclose(oracle.diffs[i, :steps], expected.numpy(), atol=2e-5)
    chosen = all_pos[::2]
    mask = torch.isin(all_pos, chosen).numpy()
    result = eval_keep_sets_remove(model, ids, y, oracle.p_ref, steps, [mask])
    expected_nll = (p - score(chosen))[torch.arange(steps), y[0, :steps]].mean().item()
    assert abs(expected_nll) > 1e-5
    assert result["delta_nll_remove"][0] == pytest.approx(expected_nll, abs=2e-5)


@torch.no_grad()
def test_real_eos_and_buffer_isolation() -> None:
    """Check preallocation and reuse with different requests and after overflow."""
    model = _tiny_model()
    ids = torch.arange(1, 13).view(1, -1)
    eos = int(model(ids)["logits"][0, -1].argmax())
    y, valid = generate_ref(model, ids, 4, [eos])
    assert valid == 1 and y[0, 0].item() == eos
    cache = KVCache(2, 12)
    a = model(ids[:, :-1], cache=cache)
    assert a["cache"] is cache and cache.length == 11
    ptrs = [k.data_ptr() for k in cache.cache_k if k is not None]
    b = model(ids[:, -1:], cache=cache)
    assert b["cache"] is cache and cache.length == 12
    assert ptrs == [k.data_ptr() for k in cache.cache_k if k is not None]
    torch.testing.assert_close(b["logits"], model(ids)["logits"][:, -1:])
    model(ids[:, :1], cache=cache)
    assert cache.pos.tolist() == [list(range(1, 13))]
    cache.reset()
    assert cache.length == 0 and cache.pos is None and cache.cache_k == [None, None]


@pytest.mark.parametrize("frac,sink,expected", [(0.05, 8, 8), (0.8, 4, 10), (0.5, 0, 6)])
def test_equal_effective_budget(frac: float, sink: int, expected: int) -> None:
    """Every constrained global mask and the oracle have exactly the declared budget."""
    ids = torch.arange(1, 13).view(1, -1)
    layers = capture_layers(_tiny_model(), ids)
    methods = run_methods_on_layers(layers, 12, frac=frac, sink=sink)
    assert oracle_kept_mask(np.ones(12), 12, frac, sink).sum() == expected
    assert len(methods) == 25
    for name, row in methods.items():
        assert row["budget"] == expected and row["keep"][:sink].all()
        assert row["keep"].sum() == (12 if name == "full_kv" else expected)