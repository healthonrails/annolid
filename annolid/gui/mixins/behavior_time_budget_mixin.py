"""Thin window mixin delegating behavior time-budget UI to BehaviorTimeBudgetController."""

from __future__ import annotations

from annolid.gui.controllers._binding import resolve_window_controller
from annolid.gui.controllers.behavior_time_budget_controller import (
    BehaviorTimeBudgetController,
)


def _controller_for(host: object) -> BehaviorTimeBudgetController:
    return resolve_window_controller(
        host,
        mixin_cls=BehaviorTimeBudgetMixin,
        prop_name="behavior_time_budget_controller",
        cache_attr="_behavior_time_budget_controller",
        factory=BehaviorTimeBudgetController,
    )


class BehaviorTimeBudgetMixin:
    """Behavior time-budget dialog and CSV/JSON export helpers."""

    @property
    def behavior_time_budget_controller(self) -> BehaviorTimeBudgetController:
        return _controller_for(self)

    def show_behavior_time_budget_dialog(self) -> None:
        """Summarise recorded behavior events using the time-budget report."""
        _controller_for(self).show_dialog()
