from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Mapping

from annolid.core.agent.gui_backend.router import (
    DirectCommandHandlers,
    DirectCommandResult,
    execute_direct_gui_command as _default_route_direct_gui_command,
)


def run_awaitable_sync(awaitable: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)
    # A loop is already running in this thread. Run the awaitable in a
    # dedicated worker thread to avoid nested-loop RuntimeError.
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, awaitable).result()


async def execute_direct_gui_command(
    *,
    prompt: str,
    parse_direct_gui_command: Callable[[str], Dict[str, Any]],
    route_direct_gui_command: Callable[..., Any],
    handlers: DirectCommandHandlers | Mapping[str, Callable[..., Any] | None],
) -> Dict[str, Any]:
    """Route direct command to the router and get back a normalized result dictionary."""
    command = parse_direct_gui_command(prompt)
    if not command:
        return DirectCommandResult().to_dict()
    if route_direct_gui_command is _default_route_direct_gui_command:
        res = await route_direct_gui_command(command, handlers=handlers)
    else:
        handler_map = (
            handlers.as_mapping()
            if isinstance(handlers, DirectCommandHandlers)
            else dict(handlers)
        )
        res = await route_direct_gui_command(command, **handler_map)
    return DirectCommandResult.from_raw(res).to_dict()
