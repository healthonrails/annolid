"""Thin window mixin delegating behavior time-budget UI to BehaviorTimeBudgetController."""

from __future__ import annotations

from annolid.gui.controllers.behavior_time_budget_controller import (
    BehaviorTimeBudgetController,
)


class BehaviorTimeBudgetMixin:
    """Behavior time-budget dialog and CSV/JSON export helpers."""

    @property
    def behavior_time_budget_controller(self) -> BehaviorTimeBudgetController:
        controller = getattr(self, "_behavior_time_budget_controller", None)
        if controller is None:
            controller = BehaviorTimeBudgetController(self)
            self._behavior_time_budget_controller = controller
        return controller

    def show_behavior_time_budget_dialog(self) -> None:
        """Summarise recorded behavior events using the time-budget report."""
        self.behavior_time_budget_controller.show_dialog()
