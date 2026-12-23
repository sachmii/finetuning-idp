"""Tests for recogdrive_ft.training.scheduler."""
import pytest
import torch

from recogdrive_ft.model.planner import UPSTREAM_DIR
from recogdrive_ft.training.scheduler import build_scheduler

pytestmark = pytest.mark.skipif(not UPSTREAM_DIR.exists(), reason="upstream repository not found")


def learning_rates(total_steps: int) -> list[float]:
    """Learning rate used by each step, followed by the one after the last step."""
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-4)
    scheduler = build_scheduler(optimizer, total_steps, lr=1e-4)
    rates = [optimizer.param_groups[0]["lr"]]
    for _ in range(total_steps):
        optimizer.step()
        scheduler.step()
        rates.append(optimizer.param_groups[0]["lr"])
    return rates


def test_warmup_peak_and_end() -> None:
    rates = learning_rates(1000)           # 15 warmup steps

    assert rates[0] == pytest.approx(1e-4 / 15)
    assert rates[14] == pytest.approx(1e-4)
    assert rates[15] == pytest.approx(1e-4)
    assert rates[1000] == pytest.approx(1e-6)
    assert rates[15:] == sorted(rates[15:], reverse=True)


def test_very_short_run_does_not_fail() -> None:
    assert len(learning_rates(1)) == 2
