from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import time
from enum import Enum, auto
from typing import Any, Dict, Optional

import zmq
import zmq.asyncio

from annolid.utils.logger import logger


class TrialState(Enum):
    """Defines the possible states of an experimental trial."""

    INTER_TRIAL_INTERVAL = auto()
    AWAITING_BEHAVIOR = auto()
    REWARD_PENDING = auto()
    TIMEOUT = auto()


class DecisionProcess:
    """
    The "brain" of the real-time experiment, implemented as a Finite State Machine.

    Subscribes to detection events from the Perception module and makes decisions
    based on the current experimental state, then pushes action commands to the
    Action module to control hardware such as a Bpod.
    """

    def __init__(
        self,
        perception_address: str,
        action_address: str,
        trial_timeout_s: float = 10.0,
        iti_duration_s: float = 5.0,
        target_behavior: str = "freezing",
        *,
        min_confidence: float = 0.0,
        camera_id: Optional[str] = None,
        reward_delay_s: float = 0.5,
        reward_duration_ms: int = 50,
        context: Optional[zmq.asyncio.Context] = None,
    ):
        self.perception_address = perception_address
        self.action_address = action_address
        self.trial_timeout_s = max(0.0, float(trial_timeout_s))
        self.iti_duration_s = max(0.0, float(iti_duration_s))
        self.target_behavior = str(target_behavior or "").strip()
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.camera_id = str(camera_id).strip() if camera_id else None
        self.reward_delay_s = max(0.0, float(reward_delay_s))
        self.reward_duration_ms = max(1, int(reward_duration_ms))

        self._owns_context = context is None
        self.context = context if context is not None else zmq.asyncio.Context()
        self.perception_sub: zmq.asyncio.Socket = self.context.socket(zmq.SUB)
        self.perception_sub.setsockopt(zmq.LINGER, 0)
        self.action_push: zmq.asyncio.Socket = self.context.socket(zmq.PUSH)
        self.action_push.setsockopt(zmq.LINGER, 0)
        with contextlib.suppress(Exception):
            self.action_push.setsockopt(zmq.SNDHWM, 8)
        with contextlib.suppress(Exception):
            self.action_push.setsockopt(zmq.IMMEDIATE, 1)

        now = time.monotonic()
        self.state: TrialState = TrialState.INTER_TRIAL_INTERVAL
        self.trial_start_time: float = now
        self.last_state_change: float = now
        self.running = True
        self.trials_started = 0
        self.rewards_triggered = 0
        self.timeouts = 0

    async def _setup(self) -> None:
        """Connects ZMQ sockets."""
        logger.info("Setting up DecisionProcess...")
        self.perception_sub.connect(self.perception_address)
        self.perception_sub.setsockopt_string(zmq.SUBSCRIBE, "detections")
        self.action_push.connect(self.action_address)
        logger.info(f"Subscribed to detections at {self.perception_address}")
        logger.info(f"Pushing actions to {self.action_address}")

    def request_stop(self) -> None:
        """Request graceful loop exit."""
        self.running = False

    async def run(self) -> None:
        """Main execution loop for the decision process."""
        try:
            await self._setup()
            logger.info(f"Decision process started. Current state: {self.state.name}")

            while self.running:
                try:
                    await self.process_state_logic()

                    if await self.perception_sub.poll(timeout=10):
                        parts = await self.perception_sub.recv_multipart()
                        if len(parts) < 2:
                            continue
                        raw_msg = parts[1]
                        detection = json.loads(
                            raw_msg.decode("utf-8")
                            if isinstance(raw_msg, (bytes, bytearray))
                            else str(raw_msg)
                        )
                        if isinstance(detection, dict):
                            await self.handle_detection(detection)

                except asyncio.CancelledError:
                    logger.info("Decision process cancellation requested.")
                    self.running = False
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    logger.warning("Ignoring malformed detection payload: %s", exc)
                except Exception as e:
                    logger.error(
                        f"An error occurred in the decision loop: {e}", exc_info=True
                    )
                    await asyncio.sleep(0.5)
        finally:
            await self._cleanup()

    async def process_state_logic(self, now: Optional[float] = None) -> None:
        """Handles time-driven state transitions using a monotonic clock."""
        current_time = time.monotonic() if now is None else float(now)

        if self.state == TrialState.INTER_TRIAL_INTERVAL:
            if current_time - self.last_state_change >= self.iti_duration_s:
                await self._transition_to(
                    TrialState.AWAITING_BEHAVIOR, now=current_time
                )

        elif self.state == TrialState.AWAITING_BEHAVIOR:
            if current_time - self.trial_start_time > self.trial_timeout_s:
                self.timeouts += 1
                await self._transition_to(TrialState.TIMEOUT, now=current_time)

        elif self.state == TrialState.REWARD_PENDING:
            if current_time - self.last_state_change >= self.reward_delay_s:
                await self._transition_to(
                    TrialState.INTER_TRIAL_INTERVAL, now=current_time
                )

        elif self.state == TrialState.TIMEOUT:
            await self._transition_to(TrialState.INTER_TRIAL_INTERVAL, now=current_time)

    @staticmethod
    def _parse_confidence(detection: Dict[str, Any]) -> Optional[float]:
        import math

        raw = detection.get("confidence", 1.0)
        try:
            value = float(raw)
        except (TypeError, ValueError):
            return None
        return value if math.isfinite(value) else None

    def _matches_detection(self, detection: Dict[str, Any]) -> bool:
        behavior = str(detection.get("behavior") or "").strip()
        if not behavior or behavior.lower() != self.target_behavior.lower():
            return False
        confidence = self._parse_confidence(detection)
        if confidence is None or confidence < self.min_confidence:
            return False
        if self.camera_id:
            metadata = detection.get("metadata")
            if not isinstance(metadata, dict):
                return False
            det_camera = str(metadata.get("camera_id") or "").strip()
            if det_camera != self.camera_id:
                return False
        return True

    async def handle_detection(
        self, detection: Dict[str, Any], *, now: Optional[float] = None
    ) -> bool:
        """Handle an incoming detection event without blocking the receive loop."""
        if self.state != TrialState.AWAITING_BEHAVIOR:
            return False
        if not self._matches_detection(detection):
            return False

        confidence = self._parse_confidence(detection)
        if confidence is None:
            return False
        logger.info(f"Target behavior '{self.target_behavior}' detected!")
        command = {
            "action": "trigger_reward_valve",
            "duration_ms": self.reward_duration_ms,
            "behavior": str(detection.get("behavior") or self.target_behavior),
            "confidence": confidence,
            "timestamp": time.time(),
        }
        try:
            await asyncio.wait_for(self.action_push.send_json(command), timeout=1.0)
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out pushing reward command to %s; downstream action receiver may be offline.",
                self.action_address,
            )
            return False
        self.rewards_triggered += 1
        await self._transition_to(TrialState.REWARD_PENDING, now=now)
        return True

    async def _transition_to(
        self, new_state: TrialState, *, now: Optional[float] = None
    ) -> None:
        """Manage state transitions and associated setup/teardown logic."""
        if self.state == new_state:
            return

        current_time = time.monotonic() if now is None else float(now)
        logger.info(f"State transition: {self.state.name} -> {new_state.name}")
        self.state = new_state
        self.last_state_change = current_time

        if new_state == TrialState.AWAITING_BEHAVIOR:
            self.trial_start_time = current_time
            self.trials_started += 1
            logger.info(
                f"New trial #{self.trials_started} started. "
                f"Waiting for '{self.target_behavior}' for {self.trial_timeout_s}s."
            )
        elif new_state == TrialState.INTER_TRIAL_INTERVAL:
            logger.info(f"Entering ITI for {self.iti_duration_s}s.")

    async def _cleanup(self) -> None:
        """Releases ZMQ resources cleanly."""
        logger.info("Cleaning up decision process resources...")
        for sock in (self.action_push, self.perception_sub):
            if sock is not None and not sock.closed:
                with contextlib.suppress(Exception):
                    sock.setsockopt(zmq.LINGER, 0)
                with contextlib.suppress(Exception):
                    sock.close(0)
        if self.context is not None and self._owns_context and not self.context.closed:
            with contextlib.suppress(Exception):
                self.context.term()
        logger.info("Cleanup complete.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Closed-loop realtime decision state machine."
    )
    parser.add_argument(
        "--perception-address",
        default="tcp://127.0.0.1:5555",
        help="ZMQ PUB address to subscribe to for detections.",
    )
    parser.add_argument(
        "--action-address",
        default="tcp://127.0.0.1:5556",
        help="ZMQ PULL address to push action commands to.",
    )
    parser.add_argument("--trial-timeout", type=float, default=10.0)
    parser.add_argument("--iti-duration", type=float, default=5.0)
    parser.add_argument("--target-behavior", default="freezing")
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--camera-id", default=None)
    parser.add_argument("--reward-delay", type=float, default=0.5)
    parser.add_argument("--reward-duration-ms", type=int, default=50)
    return parser


async def main(argv: Optional[list[str]] = None) -> None:
    """Launch the DecisionProcess from CLI arguments."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - [%(name)s] - %(message)s",
    )
    args = build_parser().parse_args(argv)
    decision_process = DecisionProcess(
        perception_address=args.perception_address,
        action_address=args.action_address,
        trial_timeout_s=args.trial_timeout,
        iti_duration_s=args.iti_duration,
        target_behavior=args.target_behavior,
        min_confidence=args.min_confidence,
        camera_id=args.camera_id,
        reward_delay_s=args.reward_delay,
        reward_duration_ms=args.reward_duration_ms,
    )

    try:
        await decision_process.run()
    except KeyboardInterrupt:
        logger.info("Main function caught KeyboardInterrupt.")
    finally:
        decision_process.request_stop()


if __name__ == "__main__":
    asyncio.run(main())
