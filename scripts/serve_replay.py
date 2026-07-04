#!/usr/bin/env python3
"""Replay policy server — serves recorded joint-angle actions via WebSocket.

Loads one HDF5 episode (produced by collect_data2.py) and replays its
``/action`` array frame-by-frame over the same protocol used by
serve_policy.py / agilex_inference_client.py.

The server never looks at the images or state sent by the client; it simply
advances its internal frame counter and returns the next action chunk.

Extra keys the client may include in the observation dict
(sent by agilex_inference_client.py --inference-mode replay):

    _replay_frame           int         Client's current episode step (debug
                                        only; server uses its own counter).
    _replay_recovering      bool        True → return a linear interpolation
                                        from the current arm position back to
                                        the first frame of the episode, then
                                        reset the internal frame counter.
    _replay_current_state   float32[14] Current joint state (recovery start).
    _replay_recovery_frames int         Length of the recovery sequence (steps).

Server metadata sent to the client on connect:

    episode_length  int   Total frames in the loaded episode.
    action_horizon  int   Frames returned per normal infer() call.

Usage (run from the openpi repo root)::

    uv run scripts/serve_replay.py \\
        --dataset-dir ~/dyx/aloha_mobile_dummy \\
        --episode-idx 0 \\
        --action-horizon 25 \\
        --port 8000
"""

import argparse
import logging
import os
import socket

import h5py
import numpy as np

from openpi_client import base_policy as _base_policy
from openpi.serving import websocket_policy_server

LOGGER = logging.getLogger("serve_replay")


# ---------------------------------------------------------------------------
# HDF5 loader
# ---------------------------------------------------------------------------

def load_episode(dataset_dir: str, episode_idx: int) -> np.ndarray:
    """Return the ``/action`` array (T, 14) from the HDF5 episode file.

    Falls back to ``/observations/qpos`` if ``/action`` is missing so that
    files collected without a master arm can still be replayed.
    """
    path = os.path.join(dataset_dir, f"episode_{episode_idx}.hdf5")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Episode file not found: {path}")

    with h5py.File(path, "r") as root:
        if "/action" in root:
            actions = root["/action"][()].astype(np.float32)
            LOGGER.info("Loaded /action from %s  shape=%s", path, actions.shape)
        elif "/observations/qpos" in root:
            actions = root["/observations/qpos"][()].astype(np.float32)
            LOGGER.warning(
                "/action not found in %s; using /observations/qpos as fallback.", path
            )
        else:
            raise KeyError(f"Neither /action nor /observations/qpos found in {path}")

    if actions.ndim != 2 or actions.shape[1] != 14:
        raise ValueError(
            f"Expected action shape (T, 14), got {actions.shape} in {path}"
        )
    return actions


# ---------------------------------------------------------------------------
# Replay policy
# ---------------------------------------------------------------------------

class ReplayPolicy(_base_policy.BasePolicy):
    """Serves recorded 14-D joint-angle actions from a single HDF5 episode.

    Thread safety: the WebSocket server calls infer() from an asyncio
    coroutine (a single thread), so no locking is needed.
    """

    def __init__(
        self,
        actions: np.ndarray,
        action_horizon: int = 25,
        default_recovery_frames: int = 60,
    ) -> None:
        self._actions = actions                         # (T, 14) float32
        self._action_horizon = action_horizon
        self._default_recovery_frames = default_recovery_frames
        self._frame: int = 0
        LOGGER.info(
            "ReplayPolicy ready — episode_length=%d  action_horizon=%d",
            len(self._actions),
            self._action_horizon,
        )

    # ------------------------------------------------------------------
    # BasePolicy interface
    # ------------------------------------------------------------------

    def infer(self, obs: dict) -> dict:
        """Return the next action chunk.

        Normal mode
        -----------
        Returns ``actions[frame : frame + action_horizon]``, padded with the
        last action if the end of the episode is reached.  The internal frame
        counter advances by ``action_horizon`` after each call.

        Recovery mode (``_replay_recovering=True``)
        -------------------------------------------
        Returns a linear interpolation from ``_replay_current_state`` to
        ``actions[0]`` over ``_replay_recovery_frames`` steps, then resets
        the internal frame counter to 0 so the next call restarts the episode.
        """
        recovering = bool(obs.get("_replay_recovering", False))

        if recovering:
            return self._recovery_chunk(obs)

        return self._normal_chunk(obs)

    def reset(self) -> None:
        self._frame = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normal_chunk(self, obs: dict) -> dict:
        client_hint = obs.get("_replay_frame", None)
        if client_hint is not None:
            LOGGER.debug(
                "infer: server_frame=%d  client_hint=%d", self._frame, client_hint
            )

        T = len(self._actions)
        frame = self._frame
        end = min(frame + self._action_horizon, T)
        chunk = self._actions[frame:end].copy()

        # Pad with the last action if episode ends within this horizon.
        shortage = self._action_horizon - len(chunk)
        if shortage > 0:
            pad = np.tile(self._actions[-1], (shortage, 1))
            chunk = np.concatenate([chunk, pad], axis=0)

        # Advance counter (clamp at T so we stay in "last frame" territory).
        self._frame = min(frame + self._action_horizon, T)

        LOGGER.info(
            "infer [replay]: frames %d-%d  (episode %d/%d)",
            frame, end - 1, self._frame, T,
        )
        return {"actions": chunk}  # (action_horizon, 14) float32

    def _recovery_chunk(self, obs: dict) -> dict:
        n = int(obs.get("_replay_recovery_frames", self._default_recovery_frames))
        n = max(2, n)

        # Current arm state (recovery start).
        raw = obs.get("_replay_current_state", None)
        if raw is None:
            LOGGER.warning("_replay_current_state missing; starting from actions[0].")
            current = self._actions[0].astype(np.float64)
        else:
            current = np.asarray(raw, dtype=np.float64).reshape(14)

        target = self._actions[0].astype(np.float64)

        # Linear interpolation: current → target over n steps.
        t = np.linspace(0.0, 1.0, n + 1)[1:]           # (n,)
        recovery = (
            current[None] + t[:, None] * (target - current)[None]
        ).astype(np.float32)                            # (n, 14)

        # Reset frame counter for the next episode.
        prev_frame = self._frame
        self._frame = 0

        LOGGER.info(
            "infer [recovery]: %d interp steps  server_frame was %d → reset to 0",
            n, prev_frame,
        )
        return {"actions": recovery}  # (n, 14) float32


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Replay policy server: serves HDF5 episode actions over WebSocket."
    )
    p.add_argument(
        "--dataset-dir",
        required=True,
        help="Directory that contains episode_N.hdf5 files.",
    )
    p.add_argument(
        "--episode-idx",
        default=0,
        type=int,
        help="Which episode to replay (default: 0).",
    )
    p.add_argument(
        "--action-horizon",
        default=25,
        type=int,
        help="Number of actions returned per infer() call (default: 25).",
    )
    p.add_argument(
        "--recovery-frames",
        default=60,
        type=int,
        help=(
            "Default recovery interpolation length used when the client does "
            "not send _replay_recovery_frames (default: 60)."
        ),
    )
    p.add_argument(
        "--port",
        default=8000,
        type=int,
        help="WebSocket port (default: 8000).",
    )
    p.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind address (default: 0.0.0.0).",
    )
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    args = parse_args()
    actions = load_episode(args.dataset_dir, args.episode_idx)

    policy = ReplayPolicy(
        actions=actions,
        action_horizon=args.action_horizon,
        default_recovery_frames=args.recovery_frames,
    )

    metadata = {
        "episode_length": len(actions),
        "action_horizon": args.action_horizon,
    }

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    LOGGER.info("Starting replay server on %s:%d  (ip: %s)", args.host, args.port, local_ip)
    LOGGER.info(
        "Episode %d — %d frames  action_horizon=%d  recovery_frames=%d",
        args.episode_idx, len(actions), args.action_horizon, args.recovery_frames,
    )

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
