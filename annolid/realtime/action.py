from __future__ import annotations

import argparse
import contextlib
import json
import logging
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional

import zmq

from annolid.utils.logger import logger

try:
    import serial  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - optional dependency

    class _MissingPySerial:
        def __init__(self, *_args, **_kwargs):
            raise ModuleNotFoundError(
                "Optional dependency 'pyserial' is required for serial hardware actions. "
                "Install it with `pip install pyserial` or pass dry_run=True."
            )

    serial = SimpleNamespace(Serial=_MissingPySerial, SerialException=Exception)


class ActionProcess:
    """
    A standalone process for controlling hardware (e.g., Bpod) via serial communication.

    Listens for JSON commands on a ZeroMQ PULL socket and translates them into
    byte sequences sent over a serial port (or logged in ``dry_run`` mode).
    """

    def __init__(
        self,
        command_address: str,
        serial_port: str,
        baud_rate: int = 115200,
        *,
        dry_run: bool = False,
        poll_timeout_ms: int = 100,
        action_bytes: Optional[Dict[str, bytes]] = None,
        context: Optional[zmq.Context] = None,
        max_executed_history: int = 1000,
        max_command_age_sec: Optional[float] = 10.0,
    ):
        self.command_address = command_address
        self.serial_port = serial_port
        self.baud_rate = int(baud_rate)
        self.dry_run = bool(dry_run)
        self.poll_timeout_ms = max(10, int(poll_timeout_ms))
        self.max_executed_history = max(1, int(max_executed_history))
        self.max_command_age_sec = (
            float(max_command_age_sec) if max_command_age_sec is not None else None
        )
        self.action_bytes: Dict[str, bytes] = {
            "trigger_reward_valve": b"A",
            **(dict(action_bytes) if action_bytes else {}),
        }

        self._owns_context = context is None
        self.context: Optional[zmq.Context] = context
        self.command_receiver: Optional[zmq.Socket] = None
        self.hardware_device: Optional[Any] = None
        self.executed_commands: list[Dict[str, Any]] = []
        self.running = True

        self.command_map: Dict[str, Callable[[Dict[str, Any]], Any]] = {
            "trigger_reward_valve": self._handle_trigger_reward,
        }

    def register_action(
        self, action_name: str, handler: Callable[[Dict[str, Any]], None]
    ) -> None:
        """Register or override a handler for a named command."""
        self.command_map[str(action_name)] = handler

    def request_stop(self) -> None:
        """Request prompt shutdown of the action loop."""
        self.running = False

    def _setup(self) -> bool:
        """Initialize ZMQ socket and connect to the serial device (unless dry-run)."""
        logger.info("Setting up ActionProcess...")

        if not self.dry_run:
            try:
                self.hardware_device = serial.Serial(
                    port=self.serial_port, baudrate=self.baud_rate, timeout=1
                )
                time.sleep(0.2)
                logger.info(f"Successfully connected to hardware on {self.serial_port}")
            except Exception as e:
                logger.critical(
                    f"FATAL: Could not connect to hardware on '{self.serial_port}'. "
                    f"Please check the port and permissions. Error: {e}"
                )
                self.hardware_device = None
                return False
        else:
            logger.info("ActionProcess running in dry-run mode (no serial hardware).")

        if self.context is None:
            self.context = zmq.Context()
        self.command_receiver = self.context.socket(zmq.PULL)
        self.command_receiver.setsockopt(zmq.LINGER, 0)
        self.command_receiver.bind(self.command_address)
        logger.info(f"ZMQ command receiver bound to {self.command_address}")
        return True

    def _record_executed_command(self, command_msg: Dict[str, Any]) -> None:
        self.executed_commands.append(dict(command_msg))
        overflow = len(self.executed_commands) - self.max_executed_history
        if overflow > 0:
            del self.executed_commands[:overflow]

    def dispatch_command(self, command_msg: Dict[str, Any]) -> bool:
        """Dispatch a single decoded command dictionary."""
        if not isinstance(command_msg, dict):
            logger.warning("Ignoring non-dict action command payload.")
            return False
        if self.max_command_age_sec is not None and "timestamp" in command_msg:
            try:
                cmd_ts = float(command_msg["timestamp"])
                age = time.time() - cmd_ts
                if age > self.max_command_age_sec:
                    logger.warning(
                        "Dropping stale action command '%s' (age=%.2fs > %.2fs).",
                        command_msg.get("action"),
                        age,
                        self.max_command_age_sec,
                    )
                    return False
            except (TypeError, ValueError):
                pass
        action_name = str(command_msg.get("action") or "").strip()
        handler = self.command_map.get(action_name)
        if handler is not None:
            result = handler(command_msg)
            if result is False:
                return False
            self._record_executed_command(command_msg)
            return True
        if action_name in self.action_bytes:
            if not self._write_hardware_bytes(
                self.action_bytes[action_name], action_name
            ):
                return False
            self._record_executed_command(command_msg)
            return True
        logger.warning(f"Received unknown command: '{action_name}'")
        return False

    def run(self) -> None:
        """Main execution loop. Polls for commands and executes them."""
        try:
            if not self._setup():
                logger.error(
                    "Cannot start run loop because hardware is not connected. Shutting down."
                )
                return

            assert self.command_receiver is not None
            poller = zmq.Poller()
            poller.register(self.command_receiver, zmq.POLLIN)

            logger.info("Action process started. Waiting for commands...")
            while self.running:
                try:
                    events = dict(poller.poll(timeout=self.poll_timeout_ms))
                    if self.command_receiver not in events:
                        continue
                    command_msg = self.command_receiver.recv_json(flags=zmq.NOBLOCK)
                    self.dispatch_command(command_msg)
                except zmq.Again:
                    continue
                except json.JSONDecodeError:
                    logger.warning("Received invalid (non-JSON) message.")
                except KeyboardInterrupt:
                    logger.info("Keyboard interrupt received. Shutting down...")
                    self.running = False
                except Exception as e:
                    logger.error(
                        f"An error occurred in the action loop: {e}", exc_info=True
                    )
        finally:
            self._cleanup()

    def _write_hardware_bytes(self, payload: bytes, action_name: str) -> bool:
        if self.dry_run:
            logger.info(
                "[dry-run] Would send command bytes %r for action: %s",
                payload,
                action_name,
            )
            return True
        if self.hardware_device is None or not getattr(
            self.hardware_device, "is_open", True
        ):
            logger.error(
                "Serial hardware device is not open; dropping action '%s'.",
                action_name,
            )
            return False
        logger.info(
            "Sending command bytes %r to hardware for action: %s",
            payload,
            action_name,
        )
        self.hardware_device.write(payload)
        return True

    def _handle_trigger_reward(self, command: Dict[str, Any]) -> bool:
        """Translate 'trigger_reward_valve' into the configured serial byte sequence."""
        reward_byte = self.action_bytes.get("trigger_reward_valve", b"A")
        return self._write_hardware_bytes(reward_byte, str(command.get("action") or ""))

    def _cleanup(self) -> None:
        """Closes all open resources."""
        logger.info("Cleaning up action process resources...")
        if self.hardware_device is not None:
            with contextlib.suppress(Exception):
                if getattr(self.hardware_device, "is_open", True):
                    self.hardware_device.close()
            self.hardware_device = None
        if self.command_receiver is not None and not self.command_receiver.closed:
            with contextlib.suppress(Exception):
                self.command_receiver.setsockopt(zmq.LINGER, 0)
            with contextlib.suppress(Exception):
                self.command_receiver.close(0)
            self.command_receiver = None
        if self.context is not None and not self.context.closed:
            if self._owns_context:
                with contextlib.suppress(Exception):
                    self.context.term()
                self.context = None
        logger.info("Cleanup complete.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Closed-loop hardware action listener over ZeroMQ."
    )
    parser.add_argument(
        "--command-address",
        default="tcp://127.0.0.1:5556",
        help="ZMQ PULL bind address (default loopback).",
    )
    parser.add_argument(
        "--serial-port",
        default="/dev/tty.usbmodemX00000000",
        help="Hardware serial port path.",
    )
    parser.add_argument("--baud-rate", type=int, default=115200)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log commands without opening a serial device.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """Launch the ActionProcess from CLI arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(name)s] - %(message)s",
    )
    args = build_parser().parse_args(argv)
    action_process = ActionProcess(
        args.command_address,
        args.serial_port,
        baud_rate=args.baud_rate,
        dry_run=bool(args.dry_run),
    )

    try:
        action_process.run()
    except KeyboardInterrupt:
        logger.info("Main function caught KeyboardInterrupt.")
    finally:
        action_process.request_stop()


if __name__ == "__main__":
    main()
