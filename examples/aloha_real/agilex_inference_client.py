#!/usr/bin/env python3
"""AgileX (Piper) bimanual ALOHA inference client.

Bridges AgileX cobot_magic ROS topics to the openpi WebSocket policy server.

ROS topology (provided by ~/cobot_magic/Piper_ros_private-ros-noetic):
  Subscribed (observations):
    /puppet/joint_left   (sensor_msgs/JointState, 7-D: 6 arm joints rad + gripper meters)
    /puppet/joint_right  (sensor_msgs/JointState, 7-D)
    /camera_f/color/image_raw  (sensor_msgs/Image, BGR/RGB)  -> cam_high
    /camera_l/color/image_raw                                -> cam_left_wrist
    /camera_r/color/image_raw                                -> cam_right_wrist
  Published (actions):
    /master/joint_left   (sensor_msgs/JointState, 7-D)
    /master/joint_right  (sensor_msgs/JointState, 7-D)

Run with system Python 3.8 (the one that has rospy).

Prerequisites:
  Terminal A: sudo bash ~/cobot_magic/Piper_ros_private-ros-noetic/can_muti_activate.sh
  Terminal B: roslaunch piper start_slave_aloha.launch mode:=1 auto_enable:=true
  Terminal C: roslaunch realsense2_camera multi_camera.launch
  Terminal D: cd ~/openpi && uv run scripts/serve_policy.py --env ALOHA --default_prompt='take the toast out of the toaster'
  Terminal E: python3 examples/aloha_real/agilex_inference_client.py
"""

import argparse
import concurrent.futures
import logging
import pathlib
import threading
import time
from typing import Dict, List, Optional

import cv2
import einops
import numpy as np

import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, JointState

from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

LOGGER = logging.getLogger("agilex_client")

# Image dimensions expected by ALOHA policy.
IMG_H = IMG_W = 224

# AgileX camera topic → policy observation key.
CAMERA_TOPIC_TO_KEY = {
    "/camera_f/color/image_raw": "cam_high",
    "/camera_l/color/image_raw": "cam_left_wrist",
    "/camera_r/color/image_raw": "cam_right_wrist",
}

# Piper gripper hardware range (meters).
PIPER_GRIPPER_MIN_M = 0.0
PIPER_GRIPPER_MAX_M = 0.08


def piper_gripper_to_aloha(meters: float) -> float:
    """Map Piper gripper meters → ALOHA normalized linear position [0, 1].

    The pi05_aloha policy expects gripper state/action in ALOHA's normalized
    linear range (0 = closed, 1 = fully open). On a Trossen this corresponds to
    [0.01844, 0.058] meters of finger travel; on a Piper the hardware range is
    [0, 0.08] meters. We linearly map Piper's range to [0, 1].
    """
    x = (float(meters) - PIPER_GRIPPER_MIN_M) / (PIPER_GRIPPER_MAX_M - PIPER_GRIPPER_MIN_M)
    return float(np.clip(x, 0.0, 1.0))


def aloha_gripper_to_piper(normalized: float) -> float:
    """Map ALOHA normalized linear gripper [0, 1] → Piper meters [0, 0.08]."""
    x = float(np.clip(normalized, 0.0, 1.0))
    return PIPER_GRIPPER_MIN_M + x * (PIPER_GRIPPER_MAX_M - PIPER_GRIPPER_MIN_M)


class LatestMessage:
    """Thread-safe holder for the most recent message of a topic."""

    def __init__(self, name: str):
        self.name = name
        self._lock = threading.Lock()
        self._value = None
        self._stamp = 0.0

    def set(self, value, stamp: float):
        with self._lock:
            self._value = value
            self._stamp = stamp

    def get(self):
        with self._lock:
            return self._value, self._stamp


class AgilexObservation:
    """Subscribes to AgileX ROS topics and exposes the policy observation."""

    def __init__(self, cam_high_only: bool = False):
        self._bridge = CvBridge()
        active_cameras = (
            {"/camera_f/color/image_raw": "cam_high"}
            if cam_high_only
            else CAMERA_TOPIC_TO_KEY
        )
        self._cams: Dict[str, LatestMessage] = {
            key: LatestMessage(key) for key in active_cameras.values()
        }
        self._left = LatestMessage("/puppet/joint_left")
        self._right = LatestMessage("/puppet/joint_right")

        for topic, key in active_cameras.items():
            rospy.Subscriber(
                topic,
                Image,
                self._make_image_cb(key),
                queue_size=1,
                tcp_nodelay=True,
            )
        rospy.Subscriber(
            "/puppet/joint_left",
            JointState,
            self._make_joint_cb(self._left),
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            "/puppet/joint_right",
            JointState,
            self._make_joint_cb(self._right),
            queue_size=1,
            tcp_nodelay=True,
        )

    def _make_image_cb(self, key: str):
        def cb(msg: Image):
            try:
                cv_img = self._bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            except Exception as e:  # noqa: BLE001
                rospy.logwarn_throttle(5.0, f"Image conversion failed for {key}: {e}")
                return
            stamp = msg.header.stamp.to_sec() if msg.header.stamp else time.time()
            self._cams[key].set(cv_img, stamp)
        return cb

    @staticmethod
    def _make_joint_cb(holder: LatestMessage):
        def cb(msg: JointState):
            stamp = msg.header.stamp.to_sec() if msg.header.stamp else time.time()
            holder.set(list(msg.position), stamp)
        return cb

    def wait_until_ready(self, timeout: float = 30.0) -> None:
        deadline = time.time() + timeout
        missing: List[str] = []
        while time.time() < deadline and not rospy.is_shutdown():
            missing = []
            for key, holder in self._cams.items():
                if holder.get()[0] is None:
                    missing.append(key)
            for name, holder in (("left", self._left), ("right", self._right)):
                if holder.get()[0] is None:
                    missing.append(f"joint_{name}")
            if not missing:
                return
            rospy.loginfo_throttle(2.0, f"Waiting for topics: {missing}")
            time.sleep(0.1)
        raise RuntimeError(f"Timed out waiting for topics: {missing}")

    def build_observation(self, prompt: Optional[str] = None) -> dict:
        left_pos, _ = self._left.get()
        right_pos, _ = self._right.get()
        if left_pos is None or right_pos is None:
            raise RuntimeError("Joint state unavailable.")
        if len(left_pos) < 7 or len(right_pos) < 7:
            raise RuntimeError(
                f"Expected 7-D joint state, got left={len(left_pos)} right={len(right_pos)}"
            )

        # 14-D state: [left_arm(6), left_grip, right_arm(6), right_grip].
        # pi05_clothes was trained on raw Piper qpos (grippers in meters, [0, 0.08]).
        # Do NOT normalize the gripper here; the model expects meters directly.
        state = np.asarray(
            list(left_pos[:7]) + list(right_pos[:7]),
            dtype=np.float32,
        )

        images = {}
        for key, holder in self._cams.items():
            rgb, _ = holder.get()
            if rgb is None:
                raise RuntimeError(f"Image not yet received for {key}")
            resized = image_tools.resize_with_pad(rgb, IMG_H, IMG_W)
            resized = image_tools.convert_to_uint8(resized)
            images[key] = einops.rearrange(resized, "h w c -> c h w")

        obs = {"state": state, "images": images}
        if prompt is not None:
            obs["prompt"] = prompt
        return obs

    def get_state(self) -> Optional[np.ndarray]:
        """Return the latest 14-D joint state without capturing images."""
        left_pos, _ = self._left.get()
        right_pos, _ = self._right.get()
        if left_pos is None or right_pos is None:
            return None
        return np.asarray(list(left_pos[:7]) + list(right_pos[:7]), dtype=np.float32)


class PipelinedPolicy:
    """Wraps a policy to enable pipelined (streaming) inference.

    While the current action chunk is being executed, the next chunk is
    prefetched asynchronously in a background thread.  This eliminates the
    inter-chunk stall (jitter) that would otherwise occur while waiting for
    inference to finish before the robot can receive new commands.

    Observation staleness is minimised by deferring the prefetch obs capture
    to the latest possible step within the current chunk: obs is sampled when
    approximately ``T_infer`` seconds remain in the chunk, so the observation
    is at most ``T_infer`` ms old when the next chunk starts executing – the
    same staleness as the original non-pipelined approach, with zero stall.

    The inference time estimate is updated after every chunk using an
    exponential moving average of the actual wall-clock elapsed time.

    Usage::

        pipelined = PipelinedPolicy(policy)
        result = pipelined.infer_sync(obs)          # first chunk, synchronous

        while True:
            prefetch_step = pipelined.prefetch_step(action_horizon, hz)
            for i, a in enumerate(actions[:action_horizon]):
                if i == prefetch_step:
                    pipelined.prefetch(obs_provider.build_observation())
                execute(a)
            result = pipelined.result()             # ~0 ms stall
    """

    _EMA_ALPHA = 0.3
    _PREFETCH_GUARD_STEPS = 2   # extra steps of margin to absorb variance

    def __init__(self, policy, initial_infer_time_s: float = 0.35) -> None:
        self._policy = policy
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._future: Optional[concurrent.futures.Future] = None
        self._submit_time: Optional[float] = None
        self._infer_time_s: float = initial_infer_time_s

    # ------------------------------------------------------------------
    # Timing helpers
    # ------------------------------------------------------------------

    @property
    def estimated_infer_time_s(self) -> float:
        """Current EMA estimate of inference round-trip time in seconds."""
        return self._infer_time_s

    def _update_estimate(self, elapsed_s: float) -> None:
        self._infer_time_s = (
            (1.0 - self._EMA_ALPHA) * self._infer_time_s
            + self._EMA_ALPHA * elapsed_s
        )

    def prefetch_step(self, action_horizon: int, hz: float) -> int:
        """Return the chunk step index at which prefetch() should be called.

        The step is chosen so that inference finishes just before the chunk
        ends, minimising observation staleness while guaranteeing the result
        is ready when needed.
        """
        infer_steps = int(self._infer_time_s * hz) + self._PREFETCH_GUARD_STEPS
        return max(0, action_horizon - infer_steps)

    # ------------------------------------------------------------------
    # Inference API
    # ------------------------------------------------------------------

    def infer_sync(self, obs: Dict) -> Dict:
        """Blocking inference – used once for the very first chunk."""
        t0 = time.time()
        result = self._policy.infer(obs)
        self._update_estimate(time.time() - t0)
        return result

    def prefetch(self, obs: Dict) -> None:
        """Start background inference for *obs* (non-blocking).

        If a previous inference is still running the call is a no-op so we
        never queue more than one pending request.
        """
        if self._future is not None and not self._future.done():
            LOGGER.warning(
                "Previous inference still in flight – prefetch skipped. "
                "Consider increasing --action-horizon."
            )
            return
        self._submit_time = time.time()
        self._future = self._executor.submit(self._policy.infer, obs)

    def result_ready(self) -> bool:
        """Return True if the prefetched result is available without blocking."""
        return self._future is not None and self._future.done()

    def result(self) -> Dict:
        """Block until the prefetched inference is ready and return its result."""
        if self._future is None:
            raise RuntimeError("No inference in flight; call prefetch() first.")
        result = self._future.result()
        if self._submit_time is not None:
            self._update_estimate(time.time() - self._submit_time)
            self._submit_time = None
        return result


class BezierBlendPolicy:
    """C¹-continuous Cubic Bézier blending between action chunks.

    Instead of switching abruptly to a new action chunk (which causes inter-chunk
    jitter), this policy constructs a Cubic Bézier curve from the current robot
    state to a connection point inside the new chunk.

    The curve guarantees C¹ continuity at both boundaries:

        C⁰: B(0) = h₀              (position match at departure)
        C¹: Ḃ(0) ∥ d̂_hist           (tangent aligned with recent motion)
        C⁰: B(1) = f_c              (position match at arrival)
        C¹: Ḃ(1) ∥ d̂_fut            (tangent aligned with future trajectory)

    Control points
    --------------
        P₀ = h₀                     last executed position
        P₁ = P₀ + λ·d̂_hist          extends along historical direction
        P₂ = P₃ − λ·d̂_fut           extends backwards along future direction
        P₃ = f_c                     connection point (index bezier_steps−1 in new chunk)

    where λ = σ·‖P₃ − P₀‖ adapts the tangent magnitude to the spatial gap,
    d̂_hist = (h₀ − h₋₁) / ‖h₀ − h₋₁‖, and
    d̂_fut = (f_{c+1} − f_{c-1}) / ‖f_{c+1} − f_{c-1}‖.

    The Bézier curve replaces the first *bezier_steps* actions of the new
    chunk.  After blending, execution continues from new_chunk[bezier_steps:].

    Left arm (joints 0-5) and right arm (joints 7-12) are blended as two
    independent groups, each with its own tangent directions and adaptive
    scale, so the two arms never share a normalization (they carry different
    magnitudes of motion).  Gripper joints (6, 13) bypass the Bézier entirely
    and track the model's commanded values directly, keeping open/close snappy.

    Usage (inside the bezier inference mode)::

        bezier = BezierBlendPolicy(policy, sigma=0.4, bezier_steps=5)

        # First chunk – synchronous
        actions = policy.infer(obs)["actions"]

        while True:
            for i, a in enumerate(actions[:action_horizon]):
                if i == prefetch_at:
                    bezier.prefetch(build_obs())
                execute(a)
                bezier.record_position(last_cmd)
                if bezier.result_ready():
                    new_chunk = bezier.result()["actions"]
                    blend, rest = bezier.compute_blend(new_chunk)
                    for b in blend:
                        execute(b)
                        bezier.record_position(last_cmd)
                    actions = rest
                    break
    """

    ARM_GROUPS = (slice(0, 6), slice(7, 13))   # left arm, right arm
    GRIPPER_IDX = (6, 13)

    def __init__(
        self,
        policy,
        sigma: float = 0.4,
        bezier_steps: int = 5,
    ) -> None:
        if bezier_steps < 2:
            raise ValueError(f"bezier_steps must be >= 2, got {bezier_steps}")
        self._policy = policy
        self._sigma = float(sigma)
        self._bezier_steps = bezier_steps
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self._future: Optional[concurrent.futures.Future] = None
        self._submit_step: Optional[int] = None
        self._h_minus_1: Optional[np.ndarray] = None
        self._h_0: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Position history
    # ------------------------------------------------------------------

    def record_position(self, pos: np.ndarray) -> None:
        """Record an executed position.  Call after each ``_execute_action``."""
        self._h_minus_1 = self._h_0
        self._h_0 = np.asarray(pos, dtype=np.float64).copy()

    @property
    def has_history(self) -> bool:
        """True when at least two consecutive positions have been recorded."""
        return self._h_minus_1 is not None and self._h_0 is not None

    # ------------------------------------------------------------------
    # Async prefetch (same pattern as PipelinedPolicy)
    # ------------------------------------------------------------------

    def prefetch(self, obs: Dict, submit_step: Optional[int] = None) -> None:
        """Start background inference for *obs* (non-blocking).

        *submit_step* is the execution step at which this observation was
        captured; it lets ``compute_blend`` skip the frames that elapse during
        inference so the connection point stays ahead of the robot instead of
        lagging behind it.  No-ops silently if a previous inference is still in
        flight so we never queue more than one pending request.
        """
        if self._future is not None and not self._future.done():
            LOGGER.warning(
                "[bezier] Previous inference still in flight – prefetch skipped."
            )
            return
        self._submit_step = submit_step
        self._future = self._executor.submit(self._policy.infer, obs)

    def elapsed_since_submit(self, current_step: int) -> int:
        """Frames executed since the in-flight obs was captured (>= 0)."""
        if self._submit_step is None:
            return 0
        return max(0, current_step - self._submit_step)

    def result_ready(self) -> bool:
        """Return True if the prefetched result is available without blocking."""
        return self._future is not None and self._future.done()

    def result(self) -> Dict:
        """Block until the prefetched inference is ready and return its result."""
        if self._future is None:
            raise RuntimeError("[bezier] No inference in flight; call prefetch() first.")
        return self._future.result()

    # ------------------------------------------------------------------
    # Bézier blend
    # ------------------------------------------------------------------

    def compute_blend(self, new_chunk: np.ndarray, skip: int = 0):
        """Compute C¹ Cubic Bézier transition from current position into *new_chunk*.

        *skip* drops the first ``skip`` frames of the new chunk before placing
        the connection point, so that a chunk predicted from a stale
        observation is re-joined at a frame that is still ahead of the robot
        (compensating for inference latency).  This is the "eliminate the stale
        action prefix" step: the connection point is at index
        ``skip + bezier_steps − 1`` and execution resumes at
        ``skip + bezier_steps``.

        Returns
        -------
        blend : np.ndarray  shape (bezier_steps, 14)  float32
            Uniformly-sampled Bézier curve from h₀ to f_c.
        remaining : np.ndarray  shape (H − skip − bezier_steps, 14)  float32
            Tail of *new_chunk* to execute after the blend completes.
        """
        skip = max(0, int(skip))
        c = skip + self._bezier_steps - 1              # connection-point index

        if self._bezier_steps < 2:
            raise RuntimeError("Need bezier_steps >= 2 to compute d̂_fut.")
        if c + 1 >= len(new_chunk):
            raise RuntimeError(
                f"skip={skip} + bezier_steps={self._bezier_steps} requires chunk "
                f"length ≥ {c + 2}, got {len(new_chunk)}."
            )

        h0 = self._h_0
        hm1 = self._h_minus_1
        new_chunk = np.asarray(new_chunk, dtype=np.float64)
        fc = new_chunk[c]
        fc_m1 = new_chunk[c - 1]
        fc_p1 = new_chunk[c + 1]

        n = self._bezier_steps
        blend = np.zeros((n, 14), dtype=np.float32)

        # ---- Arms: independent Cubic Bézier per group ----
        # B(t) = (1−t)³·P₀ + 3(1−t)²·t·P₁ + 3(1−t)·t²·P₂ + t³·P₃
        for g in self.ARM_GROUPS:
            # Direction vectors, normalized within this arm group only.
            d_hist = h0[g] - hm1[g]
            d_hist_norm = float(np.linalg.norm(d_hist))
            d_hist_hat = d_hist / d_hist_norm if d_hist_norm > 1e-8 else np.zeros_like(d_hist)

            d_fut = fc_p1[g] - fc_m1[g]
            d_fut_norm = float(np.linalg.norm(d_fut))
            d_fut_hat = d_fut / d_fut_norm if d_fut_norm > 1e-8 else np.zeros_like(d_fut)

            # Adaptive tangent scale from this group's spatial gap.
            lam = self._sigma * float(np.linalg.norm(fc[g] - h0[g]))

            P0 = h0[g]
            P1 = P0 + lam * d_hist_hat
            P2 = fc[g] - lam * d_fut_hat
            P3 = fc[g]

            for i in range(1, n + 1):
                t = i / n
                t1 = 1.0 - t
                blend[i - 1, g] = (
                    (t1 ** 3) * P0
                    + 3.0 * (t1 ** 2) * t * P1
                    + 3.0 * t1 * (t ** 2) * P2
                    + (t ** 3) * P3
                ).astype(np.float32)

        # ---- Grippers: bypass Bézier, track the model directly (snappy) ----
        # blend[i] replaces new_chunk[skip + i]; copy the model's gripper command
        # so open/close is not distorted by tangent overshoot.
        for gi in self.GRIPPER_IDX:
            for i in range(n):
                blend[i, gi] = np.float32(new_chunk[skip + i, gi])

        # ---- tail of the new chunk (after the connection point) ----
        remaining = new_chunk[c + 1:].astype(np.float32)

        return blend, remaining


class _InferResult:
    """Lightweight container for one streaming inference result."""
    __slots__ = ("obs_step", "actions")

    def __init__(self, obs_step: int, actions: np.ndarray) -> None:
        self.obs_step = obs_step
        self.actions = actions


class StreamingPolicy:
    """Continuous background inference with exponential-decay action blending.

    The inference thread captures an observation immediately after each result
    is stored, then starts the next inference right away without any pause.
    Results accumulate in a small queue.  At every execution step the caller
    queries ``get_action(current_step)`` which returns a weighted average
    across all still-valid results:

        weight_k = exp(-decay_lambda * k),  k = current_step - obs_step

    Smaller k means a fresher observation → higher weight.
    A result is pruned once its entire action horizon has been surpassed
    (current_step - obs_step >= action_horizon).
    """

    def __init__(
        self,
        policy,
        obs_provider: "AgilexObservation",
        prompt: Optional[str],
        decay_lambda: Optional[float] = None,
        max_queue: int = 8,
    ) -> None:
        self._policy = policy
        self._obs_provider = obs_provider
        self._prompt = prompt
        self._decay_lambda = decay_lambda
        self._max_queue = max_queue
        self._lock = threading.Lock()
        self._results: List[_InferResult] = []
        self._step: int = 0          # written by executor, read by infer thread
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._first_event = threading.Event()
        self._on_new_chunk = None  # optional callback(chunk: np.ndarray, step: int)

    def start(self) -> None:
        """Spawn the continuous inference daemon thread."""
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the inference thread to stop (best-effort)."""
        self._running = False

    def set_step(self, step: int) -> None:
        """Call once per execution step so the infer thread knows the current time."""
        self._step = step

    def wait_for_first_result(self, timeout: float = 120.0) -> None:
        """Block until at least one inference result is available."""
        if not self._first_event.wait(timeout):
            raise RuntimeError(
                f"[streaming] Timed out after {timeout:.0f}s waiting for first inference result. "
                "Check server logs and ensure the model finished loading before starting the client."
            )

    def _loop(self) -> None:
        consecutive_errors = 0
        while self._running:
            try:
                obs_step = self._step
                obs = self._obs_provider.build_observation(prompt=self._prompt)
                result = self._policy.infer(obs)
                actions = np.asarray(result["actions"])
                with self._lock:
                    self._results.append(_InferResult(obs_step=obs_step, actions=actions))
                    if len(self._results) > self._max_queue:
                        self._results.pop(0)
                consecutive_errors = 0
                self._first_event.set()
                if self._on_new_chunk is not None:
                    self._on_new_chunk(actions, obs_step)
            except Exception as exc:  # noqa: BLE001
                consecutive_errors += 1
                # Always log first error; then throttle to every 5 failures.
                if consecutive_errors == 1 or consecutive_errors % 5 == 0:
                    LOGGER.warning(
                        "[streaming] Inference error #%d: %s", consecutive_errors, exc
                    )
                # Back off so we don't spin-flood the server on persistent failures.
                time.sleep(min(0.5 * consecutive_errors, 5.0))

    def get_action(self, current_step: int) -> Optional[np.ndarray]:
        """Return the decay-weighted average action for *current_step*.

        Returns ``None`` if no valid result covers *current_step* yet.
        Prunes results whose entire action horizon has been surpassed.
        """
        with self._lock:
            alive: List[_InferResult] = []
            valid_k: List[int] = []
            valid_a: List[np.ndarray] = []
            for r in self._results:
                k = current_step - r.obs_step
                if k >= len(r.actions):
                    continue  # completely outdated – prune
                alive.append(r)
                if k >= 0:
                    valid_k.append(k)
                    valid_a.append(r.actions[k])
            self._results = alive

        if not valid_k:
            return None

        if self._decay_lambda is None:
            # Use only the freshest valid action when no decay rate is specified.
            latest_idx = int(np.argmax(np.array(valid_k, dtype=np.int32)))
            return np.asarray(valid_a[latest_idx], dtype=np.float32)

        ks = np.array(valid_k, dtype=np.float32)
        weights = np.exp(-self._decay_lambda * ks)
        weights /= weights.sum()
        blended = np.zeros_like(valid_a[0], dtype=np.float32)
        for w, a in zip(weights, valid_a):
            blended += w * np.asarray(a, dtype=np.float32)
        return blended


class ContinuousPolicy:
    """Background inference that always exposes only the latest prediction.

    Unlike StreamingPolicy there is no result queue, decay blending, or step
    alignment.  The inference thread fires immediately after each result is
    stored, and the execution loop reads the result via ``poll()``.

    ``poll()`` returns a ``(generation, actions)`` pair.  ``generation`` is a
    monotonically increasing integer that bumps on every new result; callers
    compare it to the value from the previous poll to detect new predictions.
    """

    def __init__(
        self,
        policy,
        obs_provider: "AgilexObservation",
        prompt: Optional[str],
    ) -> None:
        self._policy = policy
        self._obs_provider = obs_provider
        self._prompt = prompt
        self._lock = threading.Lock()
        self._actions: Optional[np.ndarray] = None
        self._generation: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._first_event = threading.Event()

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def wait_for_first_result(self, timeout: float = 60.0) -> None:
        if not self._first_event.wait(timeout):
            raise RuntimeError(
                "[continuous] Timed out waiting for first inference result."
            )

    def poll(self):
        """Return ``(generation, actions)`` for the latest result.

        ``generation`` starts at 0 and increments each time a new prediction
        arrives.  ``actions`` is a float32 ndarray of shape (H, 14).
        """
        with self._lock:
            return self._generation, self._actions

    def _loop(self) -> None:
        while self._running:
            try:
                obs = self._obs_provider.build_observation(prompt=self._prompt)
                result = self._policy.infer(obs)
                actions = np.asarray(result["actions"], dtype=np.float32)
                with self._lock:
                    self._actions = actions
                    self._generation += 1
                self._first_event.set()
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("[continuous] Inference error: %s", exc)


class AgilexActionPublisher:
    """Publishes 14-D action chunks back to /master/joint_{left,right}."""

    JOINT_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]

    def __init__(self):
        self._pub_left = rospy.Publisher(
            "/master/joint_left", JointState, queue_size=1, tcp_nodelay=True
        )
        self._pub_right = rospy.Publisher(
            "/master/joint_right", JointState, queue_size=1, tcp_nodelay=True
        )
        time.sleep(0.5)  # publisher warmup

    def publish_action(self, action14: np.ndarray) -> None:
        if action14.shape[-1] != 14:
            raise ValueError(f"Expected 14-D action, got shape {action14.shape}")

        now = rospy.Time.now()

        left = JointState()
        left.header.stamp = now
        left.name = self.JOINT_NAMES
        left.position = [float(x) for x in action14[:7]]
        left.velocity = [0.0] * 7
        left.effort = [0.0] * 7

        right = JointState()
        right.header.stamp = now
        right.name = self.JOINT_NAMES
        right.position = [float(x) for x in action14[7:14]]
        right.velocity = [0.0] * 7
        right.effort = [0.0] * 7

        self._pub_left.publish(left)
        self._pub_right.publish(right)


class EpisodeBuffer:
    """Accumulates per-step states/actions and per-inference images for one run.

    Each call to the script creates one ``episode_XXXXXX.npz`` file in
    ``save_dir``.  The episode index is auto-incremented so successive runs
    append rather than overwrite ("continue from last run" behaviour).

    Saved arrays inside the .npz
    -----------------------------
    qpos              (T, 14)        joint positions at every executed step
    actions           (T, 14)        sent to robot: post vel/accel clamping
    model_actions     (T, 14)        model raw output per step (pre-clamping)
    timestamps        (T,)           wall-clock time (seconds) at every step
    infer_steps       (K,)  int32    step index when each inference obs was taken
    infer_qpos        (K, 14)        joint state at inference time
    infer_chunks      (K, H, 14)     full action chunk from each inference call
    infer_chunk_steps (K,)  int32    execution step when each chunk was produced
    infer_cam_high          (K, 3, H, W) uint8
    infer_cam_left_wrist    (K, 3, H, W) uint8
    infer_cam_right_wrist   (K, 3, H, W) uint8
    """

    def __init__(self, save_dir: str) -> None:
        self._dir = pathlib.Path(save_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._idx = self._next_index()
        self._qpos: List[np.ndarray] = []
        self._actions: List[np.ndarray] = []
        self._model_actions: List[np.ndarray] = []
        self._timestamps: List[float] = []
        self._infer_steps: List[int] = []
        self._infer_qpos: List[np.ndarray] = []
        self._infer_cams: Dict[str, List[np.ndarray]] = {
            "cam_high": [], "cam_left_wrist": [], "cam_right_wrist": []
        }
        self._infer_chunks: List[np.ndarray] = []
        self._infer_chunk_steps: List[int] = []

    @property
    def episode_index(self) -> int:
        return self._idx

    @property
    def num_steps(self) -> int:
        return len(self._actions)

    def _next_index(self) -> int:
        indices = [
            int(p.stem.rsplit("_", 1)[-1])
            for p in self._dir.glob("episode_*.npz")
            if p.stem.rsplit("_", 1)[-1].isdigit()
        ]
        return (max(indices) + 1) if indices else 0

    def record_step(
        self,
        qpos: np.ndarray,
        sent_action: np.ndarray,
        model_action: Optional[np.ndarray] = None,
    ) -> None:
        """Record one executed step.

        sent_action: published to the robot (after vel/accel clamping).
        model_action: raw model prediction for this step (before clamping).
        """
        self._qpos.append(qpos.copy())
        self._actions.append(sent_action.copy())
        self._timestamps.append(time.time())
        if model_action is not None:
            self._model_actions.append(np.asarray(model_action, dtype=np.float32).copy())

    def record_obs(self, obs: dict, step: int) -> None:
        """Record one inference observation (state + three camera images)."""
        self._infer_steps.append(step)
        self._infer_qpos.append(obs["state"].copy())
        for key in self._infer_cams:
            self._infer_cams[key].append(obs["images"][key].copy())

    def record_infer_chunk(self, chunk: np.ndarray, step: int) -> None:
        """Record the full action chunk returned by one inference call."""
        self._infer_chunks.append(np.asarray(chunk, dtype=np.float32).copy())
        self._infer_chunk_steps.append(step)

    def save(self) -> Optional[str]:
        """Flush buffered data to a compressed .npz file. Returns path or None."""
        if not self._actions:
            return None
        path = self._dir / f"episode_{self._idx:06d}.npz"
        data: dict = {
            "qpos": np.stack(self._qpos),
            "actions": np.stack(self._actions),
            "timestamps": np.array(self._timestamps, dtype=np.float64),
        }
        if self._model_actions and len(self._model_actions) == len(self._actions):
            data["model_actions"] = np.stack(self._model_actions)
        if self._infer_steps:
            data["infer_steps"] = np.array(self._infer_steps, dtype=np.int32)
            data["infer_qpos"] = np.stack(self._infer_qpos)
            for key, frames in self._infer_cams.items():
                data[f"infer_{key}"] = np.stack(frames)
        if self._infer_chunks:
            try:
                data["infer_chunks"] = np.stack(self._infer_chunks)
            except ValueError:
                pass  # chunks with mismatched shapes – skip stacking
            data["infer_chunk_steps"] = np.array(self._infer_chunk_steps, dtype=np.int32)
        np.savez_compressed(str(path), **data)
        return str(path)


def _execute_action(
    a: np.ndarray,
    last_cmd: Optional[np.ndarray],
    max_arm_vel: float,
    max_gripper_vel: float,
    action_pub: "AgilexActionPublisher",
    dry_run: bool,
) -> np.ndarray:
    """Apply per-step displacement limiting and publish one 14-D action.

    Arm joints (0-5 left, 7-12 right) are treated as two independent groups.
    Within each group, if the largest per-step displacement (rad/step) exceeds
    max_arm_vel all joints in that group are scaled proportionally.  Grippers
    (6, 13) are limited independently by max_gripper_vel (m/step) and then
    clamped to the hardware range.
    """
    a = np.array(a, dtype=np.float32)

    if last_cmd is not None:
        delta = a - last_cmd

        # --- Arm groups: proportional displacement scaling ---
        for idx_slice in (slice(0, 6), slice(7, 13)):
            peak = float(np.abs(delta[idx_slice]).max())
            if max_arm_vel > 0 and peak > max_arm_vel:
                scale = max_arm_vel / peak
                a[idx_slice] = last_cmd[idx_slice] + delta[idx_slice] * scale

        # --- Grippers: independent displacement clip then hardware clamp ---
        for gi in (6, 13):
            if max_gripper_vel > 0:
                if abs(delta[gi]) > max_gripper_vel:
                    a[gi] = float(last_cmd[gi] + delta[gi] * (max_gripper_vel / abs(delta[gi])))

    a[6] = float(np.clip(a[6], PIPER_GRIPPER_MIN_M, PIPER_GRIPPER_MAX_M))
    a[13] = float(np.clip(a[13], PIPER_GRIPPER_MIN_M, PIPER_GRIPPER_MAX_M))

    if dry_run:
        rospy.loginfo_throttle(0.5, f"[dry-run] action = {a.tolist()}")
    else:
        action_pub.publish_action(a)
    return a


class ActionSmoother:
    """Exponential moving average on the commanded target position.

    Suppresses large-amplitude oscillations from inter-chunk prediction
    disagreement.  Each call returns:

        smooth[t] = alpha * raw[t] + (1 - alpha) * smooth[t-1]

    alpha = 1.0  → no smoothing (pass-through).
    alpha = 0.4  → time constant ≈ 2 steps; a 0.10-rad jump is reduced
                   to ~0.04 rad on the first step and absorbed over ~5 steps.
    alpha = 0.2  → stronger smoothing; 0.10-rad jump becomes ~0.02 rad first step.

    Gripper joints (indices 6, 13) are passed through without smoothing so
    that open/close commands remain snappy.
    """

    GRIPPER_IDX = (6, 13)

    def __init__(self, alpha: float) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"smooth_alpha must be in (0, 1], got {alpha}")
        self._alpha = float(alpha)
        self._target: Optional[np.ndarray] = None

    def smooth(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32)
        if self._alpha >= 1.0 or self._target is None:
            self._target = a.copy()
            return self._target.copy()
        self._target = self._alpha * a + (1.0 - self._alpha) * self._target
        # Grippers are pass-through: always follow raw action.
        for gi in self.GRIPPER_IDX:
            if gi < len(a):
                self._target[gi] = a[gi]
        return self._target.copy()


def _compute_interp_steps(
    target: np.ndarray,
    last_cmd: Optional[np.ndarray],
    prev_cmd: Optional[np.ndarray],
    max_accel: float,
    max_steps: int = 8,
) -> int:
    """Return the number of physical sub-steps to reach *target* without
    exceeding *max_accel* ((rad/step)/step) on any arm joint.

    Velocity is the per-step displacement (rad/step); acceleration is the
    change in that displacement between consecutive steps ((rad/step)/step).
    Left arm (joints 0-5) and right arm (joints 7-12) are evaluated as
    independent groups; the larger requirement governs.  Grippers are not
    checked here (displacement-limited separately by _execute_action).
    """
    if last_cmd is None or prev_cmd is None or max_accel <= 0:
        return 1
    n_steps = 1
    last_cmd = np.asarray(last_cmd, dtype=np.float32)
    prev_cmd = np.asarray(prev_cmd, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    for idx_slice in (slice(0, 6), slice(7, 13)):
        v_prev = last_cmd[idx_slice] - prev_cmd[idx_slice]    # rad/step
        v_target = target[idx_slice] - last_cmd[idx_slice]    # rad/step
        peak_dv = float(np.abs(v_target - v_prev).max())      # (rad/step)/step
        if peak_dv > max_accel:
            n_steps = max(n_steps, int(np.ceil(peak_dv / max_accel)))
    return min(n_steps, max_steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1", help="serve_policy host")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument(
        "--action-horizon",
        default=25,
        type=int,
        help="Number of actions to execute from each inferred chunk before re-querying.",
    )
    parser.add_argument(
        "--max-hz",
        default=40.0,
        type=float,
        help="Action execution rate (Hz). AgileX collects/trains at 40 Hz.",
    )
    parser.add_argument(
        "--max-steps",
        default=2000,
        type=int,
        help="Maximum total action steps before stopping (safety).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Override the language prompt. If unset, the server's default_prompt is used.",
    )
    parser.add_argument(
        "--max-arm-vel",
        default=0.05,
        type=float,
        help=(
            "Max per-step displacement (rad/step) for each arm group (joints 0-5 left, "
            "7-12 right).  If the largest displacement in a group would exceed this, all "
            "joints in that group are scaled proportionally. "
            "Training data p95 ≈ 0.02–0.04 rad/step at 30 Hz. "
            "Set to <=0 to disable."
        ),
    )
    parser.add_argument(
        "--max-gripper-vel",
        default=0.003,
        type=float,
        help=(
            "Max per-step displacement (m/step) for each gripper independently. "
            "Training data p95 ≈ 0.002 m/step at 30 Hz. "
            "Set to <=0 to disable."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not publish actions; just log them.",
    )
    parser.add_argument(
        "--inference-mode",
        choices=["blocking", "pipelined", "predict-ahead", "bezier", "streaming", "interpolated", "replay"],
        default="blocking",
        help=(
            "Inference execution mode. "
            "'blocking': original sequential request-reply (causes inter-chunk stall). "
            "'pipelined': adaptive async prefetch; obs captured ~T_infer before chunk end "
            "so staleness matches blocking, but with zero stall. "
            "'predict-ahead': submit inference a fixed n_predict steps before chunk end; "
            "skip the first n_predict actions of the result (they cover the elapsed overlap). "
            "'bezier': async prefetch + C¹-continuous Cubic Bézier blending at chunk "
            "boundaries.  Constructs a Bézier curve from the current robot state to a "
            "connection point in the new chunk, guaranteeing position and velocity "
            "continuity without EMA smoothing. "
            "'streaming': continuous background inference; each step blends all valid "
            "results with exponential-decay weights (fresher obs = higher weight). "
            "'interpolated': like streaming, but if the arm acceleration between consecutive "
            "commanded positions exceeds --max-accel, extra linearly-interpolated sub-steps "
            "are inserted to keep velocity changes smooth. "
            "'replay': serve_replay.py companion mode — executes recorded episode actions "
            "frame-by-frame and automatically recovers to the start pose when the episode "
            "ends.  Sends _replay_frame / _replay_recovering / _replay_current_state / "
            "_replay_recovery_frames to the server on every infer() call."
        ),
    )
    parser.add_argument(
        "--n-predict",
        type=int,
        default=5,
        metavar="N",
        help=(
            "[predict-ahead mode only] Number of steps before chunk end to submit inference. "
            "The first N actions of each new chunk are discarded (they cover the N overlap steps). "
            "Effective steps per cycle = action-horizon - N. "
            "Requires action-horizon >= 2*N. Default: 5."
        ),
    )
    parser.add_argument(
        "--bezier-steps",
        type=int,
        default=5,
        metavar="N",
        help=(
            "[bezier mode only] Number of Bézier curve samples that replace the "
            "first N actions of each new chunk.  The connection point is at index "
            "N−1 in the new chunk.  Must be ≥ 2.  Larger values create longer, "
            "smoother transitions but discard more of the new prediction.  "
            "Default: 5."
        ),
    )
    parser.add_argument(
        "--bezier-sigma",
        type=float,
        default=0.4,
        metavar="S",
        help=(
            "[bezier mode only] Tangent-length scale factor σ.  The control-point "
            "extension λ = σ·‖f_c − h₀‖ grows proportionally to the spatial gap.  "
            "Smaller σ (0.2–0.3) → tighter, more direct transitions.  "
            "Larger σ (0.5–0.7) → more exaggerated tangents, smoother but "
            "potentially overshooting.  Default: 0.4."
        ),
    )
    parser.add_argument(
        "--decay-lambda",
        type=float,
        default=None,
        metavar="L",
        help=(
            "[streaming mode only] Exponential decay rate for action blending. "
            "weight_k = exp(-L * k) where k = current_step - obs_step. "
            "If omitted, only the freshest valid action is used."
        ),
    )
    parser.add_argument(
        "--max-accel",
        default=0.025,
        type=float,
        metavar="A",
        help=(
            "[interpolated mode only] Max per-step velocity change ((rad/step)/step) "
            "for each arm group.  Velocity here is the per-step displacement (rad/step); "
            "acceleration is the change in that value between consecutive steps. "
            "If the peak exceeds this, extra interpolation steps are inserted. "
            "Left arm (0-5) and right arm (7-12) are evaluated independently. "
            "Set to <=0 to disable. Default: 0.025."
        ),
    )
    parser.add_argument(
        "--max-interp-steps",
        default=8,
        type=int,
        metavar="N",
        help=(
            "[interpolated mode only] Hard cap on the number of physical sub-steps "
            "inserted per logical action step. Prevents runaway slowdown in pathological "
            "cases. Default: 8."
        ),
    )
    parser.add_argument(
        "--recovery-frames",
        default=60,
        type=int,
        metavar="N",
        help=(
            "[replay mode] Number of interpolation steps used to move the arm "
            "smoothly from its end-of-episode position back to the first frame "
            "of the episode before the next repetition begins. Default: 60."
        ),
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        metavar="PATH",
        help=(
            "Directory to save observations and actions. Each run writes one "
            "episode_XXXXXX.npz file. Automatically continues from the last "
            "episode if the directory already exists. Omit to disable recording."
        ),
    )
    parser.add_argument(
        "--cam-high-only",
        action="store_true",
        help=(
            "Use only the main front camera (cam_high) for inference. "
            "Wrist cameras are not subscribed. On the server side, missing "
            "wrist cameras are automatically replaced with black images and "
            "image_mask=False, so no server changes are required. "
            "Useful when wrist cameras are unavailable or to reduce bandwidth."
        ),
    )
    parser.add_argument(
        "--smooth-alpha",
        default=1.0,
        type=float,
        metavar="A",
        help=(
            "Exponential smoothing factor applied to the model target position "
            "before velocity limiting (alpha in (0, 1]; default 1.0 = off). "
            "smooth[t] = alpha * model[t] + (1-alpha) * smooth[t-1]. "
            "Suppresses large-amplitude inter-chunk oscillations: with alpha=0.4 "
            "a 0.10-rad jump is absorbed over ~5 steps instead of applied instantly. "
            "Gripper joints (6, 13) bypass smoothing and always track the raw action. "
            "Recommended starting value: 0.4 for 30 Hz."
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    rospy.init_node("agilex_inference_client", anonymous=True)
    rospy.loginfo("Initializing AgileX inference client...")

    obs_provider = AgilexObservation(cam_high_only=args.cam_high_only)
    action_pub = AgilexActionPublisher()

    cam_desc = "cam_high only" if args.cam_high_only else "cam_high + cam_left_wrist + cam_right_wrist"
    rospy.loginfo(f"Waiting for ROS topics (joints + {cam_desc})...")
    obs_provider.wait_until_ready(timeout=60.0)
    rospy.loginfo("All topics live.")

    raw_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host, port=args.port
    )
    metadata = raw_policy.get_server_metadata()
    rospy.loginfo(f"Server metadata: {metadata}")

    rate = rospy.Rate(args.max_hz)
    total_steps = 0
    last_cmd: Optional[np.ndarray] = None
    smoother = ActionSmoother(args.smooth_alpha)
    if args.smooth_alpha < 1.0:
        rospy.loginfo(f"Action smoothing enabled: alpha={args.smooth_alpha}")

    buffer: Optional[EpisodeBuffer] = (
        EpisodeBuffer(args.save_dir) if args.save_dir else None
    )
    if buffer is not None:
        rospy.loginfo(
            f"Recording to '{args.save_dir}' "
            f"(episode {buffer.episode_index:06d})"
        )

    rospy.loginfo(f"Inference mode: {args.inference_mode}")

    # ==================================================================
    # Mode 1 – Blocking (original sequential request-reply)
    # ==================================================================
    # obs → [wait ~T_infer] → execute chunk → obs → [wait ~T_infer] → …
    # Simple but causes an inter-chunk stall of ~T_infer every cycle.
    # ==================================================================
    if args.inference_mode == "blocking":
        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                obs = obs_provider.build_observation(prompt=args.prompt)
                if buffer is not None:
                    buffer.record_obs(obs, total_steps)
                t0 = time.time()
                result = raw_policy.infer(obs)
                actions = np.asarray(result["actions"])
                rospy.loginfo(
                    f"[blocking] Chunk: shape={actions.shape}, "
                    f"infer={(time.time() - t0) * 1000:.1f}ms"
                )
                if buffer is not None:
                    buffer.record_infer_chunk(actions, total_steps)
                for a in actions[: args.action_horizon]:
                    if rospy.is_shutdown() or total_steps >= args.max_steps:
                        break
                    a_smooth = smoother.smooth(a)
                    last_cmd = _execute_action(
                        a_smooth, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )
                    if buffer is not None:
                        qpos = obs_provider.get_state()
                        if qpos is not None:
                            buffer.record_step(qpos, last_cmd, a)
                    total_steps += 1
                    rate.sleep()
                # time.sleep(0.2)  # pause between chunks
        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(f"[record] Episode saved → {ep} ({buffer.num_steps} steps)")
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 2 – Pipelined (adaptive prefetch, minimal obs staleness)
    # ==================================================================
    # Obs is captured ~T_infer ms before chunk end so inference finishes
    # just in time.  Obs staleness ≈ T_infer (same as blocking) but
    # inter-chunk stall ≈ 0 ms.  Prefetch step is auto-tuned via EMA.
    # ==================================================================
    elif args.inference_mode == "pipelined":
        policy = PipelinedPolicy(raw_policy)
        obs = obs_provider.build_observation(prompt=args.prompt)
        if buffer is not None:
            buffer.record_obs(obs, 0)
        result = policy.infer_sync(obs)
        actions = np.asarray(result["actions"])
        chunk_len = len(actions)
        if chunk_len < args.action_horizon:
            rospy.logwarn(
                f"[pipelined] Model output length ({chunk_len}) < "
                f"--action-horizon ({args.action_horizon}); "
                f"clamping to {chunk_len}."
            )
        rospy.loginfo(
            f"[pipelined] First chunk: shape={actions.shape}, "
            f"est_infer={policy.estimated_infer_time_s * 1000:.0f}ms"
        )
        if buffer is not None:
            buffer.record_infer_chunk(actions, 0)
        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                eff_horizon = min(args.action_horizon, len(actions))
                prefetch_at = policy.prefetch_step(eff_horizon, args.max_hz)
                prefetched = False
                for step_in_chunk, a in enumerate(actions[: eff_horizon]):
                    if rospy.is_shutdown() or total_steps >= args.max_steps:
                        break
                    if step_in_chunk == prefetch_at and not prefetched:
                        _pobs = obs_provider.build_observation(prompt=args.prompt)
                        if buffer is not None:
                            buffer.record_obs(_pobs, total_steps)
                        policy.prefetch(_pobs)
                        prefetched = True
                    a_smooth = smoother.smooth(a)
                    last_cmd = _execute_action(
                        a_smooth, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )
                    if buffer is not None:
                        qpos = obs_provider.get_state()
                        if qpos is not None:
                            buffer.record_step(qpos, last_cmd, a)
                    total_steps += 1
                    rate.sleep()
                    if prefetched and policy.result_ready():
                        remaining = eff_horizon - step_in_chunk - 1
                        if remaining > 0:
                            rospy.loginfo(
                                f"[pipelined] Result ready {remaining} steps early; "
                                "switching to new chunk immediately."
                            )
                        break  # switch to new actions right away
                if not prefetched:
                    break  # loop exited before prefetch step; nothing in flight
                t_wait = time.time()
                result = policy.result()
                wait_ms = (time.time() - t_wait) * 1000
                if wait_ms > 20.0:
                    rospy.logwarn(
                        f"[pipelined] Waited {wait_ms:.1f}ms "
                        f"(prefetch_at={prefetch_at}, "
                        f"est_infer={policy.estimated_infer_time_s * 1000:.0f}ms). "
                        "Consider increasing --action-horizon."
                    )
                else:
                    rospy.loginfo(
                        f"[pipelined] stall={wait_ms:.1f}ms, "
                        f"prefetch_at={prefetch_at}, "
                        f"est_infer={policy.estimated_infer_time_s * 1000:.0f}ms"
                    )
                actions = np.asarray(result["actions"])
                if buffer is not None:
                    buffer.record_infer_chunk(actions, total_steps)
        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(f"[record] Episode saved → {ep} ({buffer.num_steps} steps)")
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 3 – Predict-ahead (fixed overlap, deterministic skip)
    # ==================================================================
    # Submit inference N (= n_predict) steps before the current cycle
    # ends.  When the result arrives the first N actions already
    # correspond to elapsed time, so they are discarded.  Effective
    # steps per cycle = action_horizon - N.
    #
    # Timing (action_horizon=25, n_predict=5, 40 Hz → 25 ms/step):
    #   Cycle length   = 25 - 5 = 20 steps (500 ms)
    #   Prefetch at    = step 15  (5 steps = 125 ms before end)
    #   Inference must finish within 125 ms for 0 ms stall.
    #   Obs staleness  = 5 × 25 ms = 125 ms (fresher than blocking ~300 ms)
    # ==================================================================
    elif args.inference_mode == "predict-ahead":
        n_predict = args.n_predict
        if n_predict <= 0 or n_predict >= args.action_horizon:
            raise ValueError(
                f"--n-predict ({n_predict}) must satisfy 0 < n_predict < action_horizon "
                f"({args.action_horizon})."
            )
        if args.action_horizon < 2 * n_predict:
            rospy.logwarn(
                f"[predict-ahead] action_horizon ({args.action_horizon}) < 2*n_predict "
                f"({2 * n_predict}): prefetch will fire at step 0, leaving no margin."
            )

        policy = PipelinedPolicy(raw_policy)
        obs = obs_provider.build_observation(prompt=args.prompt)
        if buffer is not None:
            buffer.record_obs(obs, 0)
        result = policy.infer_sync(obs)
        actions = np.asarray(result["actions"])
        chunk_len = len(actions)
        if chunk_len < args.action_horizon:
            rospy.logwarn(
                f"[predict-ahead] Model output length ({chunk_len}) < "
                f"--action-horizon ({args.action_horizon}); "
                f"clamping effective horizon to {chunk_len}."
            )
        rospy.loginfo(
            f"[predict-ahead] n_predict={n_predict}, "
            f"effective_steps={min(args.action_horizon, chunk_len) - n_predict}, "
            f"first chunk shape={actions.shape}"
        )
        if buffer is not None:
            buffer.record_infer_chunk(actions, 0)

        # First cycle executes the full (clamped) action_horizon without skipping.
        execute_steps = min(args.action_horizon, len(actions))
        skip_steps = 0

        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                # Clamp to actual available actions in case chunk_len < action_horizon.
                eff_exec = min(execute_steps, len(actions) - skip_steps)
                # Submit inference n_predict steps before this cycle ends.
                prefetch_at = max(0, eff_exec - n_predict)
                prefetched = False
                for step_in_exec, a in enumerate(
                    actions[skip_steps : skip_steps + eff_exec]
                ):
                    if rospy.is_shutdown() or total_steps >= args.max_steps:
                        break
                    if step_in_exec == prefetch_at and not prefetched:
                        _pobs = obs_provider.build_observation(prompt=args.prompt)
                        if buffer is not None:
                            buffer.record_obs(_pobs, total_steps)
                        policy.prefetch(_pobs)
                        prefetched = True
                    a_smooth = smoother.smooth(a)
                    last_cmd = _execute_action(
                        a_smooth, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )
                    if buffer is not None:
                        qpos = obs_provider.get_state()
                        if qpos is not None:
                            buffer.record_step(qpos, last_cmd, a)
                    total_steps += 1
                    rate.sleep()
                if not prefetched:
                    break  # loop exited before prefetch step; nothing in flight
                t_wait = time.time()
                result = policy.result()
                wait_ms = (time.time() - t_wait) * 1000
                if wait_ms > 20.0:
                    rospy.logwarn(
                        f"[predict-ahead] Waited {wait_ms:.1f}ms. "
                        f"Increase n_predict (currently {n_predict}) "
                        "to give inference more overlap time."
                    )
                else:
                    rospy.loginfo(
                        f"[predict-ahead] stall={wait_ms:.1f}ms, "
                        f"skip={skip_steps}, exec={eff_exec}, "
                        f"prefetch_at={prefetch_at}"
                    )
                actions = np.asarray(result["actions"])
                if buffer is not None:
                    buffer.record_infer_chunk(actions, total_steps)
                # Subsequent cycles: skip first n_predict actions;
                # execute_steps is the requested length (clamped in eff_exec above).
                skip_steps = n_predict
                execute_steps = args.action_horizon - n_predict
        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(f"[record] Episode saved → {ep} ({buffer.num_steps} steps)")
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 4 – Bézier (async prefetch + C¹ Cubic Bézier chunk blending)
    # ==================================================================
    # Like pipelined but instead of switching abruptly to the new chunk,
    # a Cubic Bézier curve is constructed from the current robot state (h₀)
    # to a connection point (f_c) inside the new chunk.  The curve
    # guarantees C¹ continuity — both position and velocity match at the
    # boundaries — eliminating inter-chunk jitter without EMA smoothing.
    #
    # Control points (left arm 0-5 and right arm 7-12 blended independently;
    # grippers 6,13 bypass the Bézier and track the model directly):
    #   P₀ = h₀                  last executed position
    #   P₁ = P₀ + λ·d̂_hist        extends along historical direction
    #   P₂ = P₃ − λ·d̂_fut         extends backwards along future direction
    #   P₃ = f_c                  new_chunk[skip + bezier_steps − 1]
    #
    #   λ = σ·‖P₃ − P₀‖          adaptive tangent scale (per arm group)
    #   d̂_hist = (h₀−h₋₁)/‖·‖    historical direction
    #   d̂_fut  = (f_{c+1}−f_{c-1})/‖·‖  future direction
    #
    # 'skip' = frames elapsed during inference; dropping that stale prefix
    # keeps the connection point ahead of the robot (no backward regression).
    # After blending, execution continues from new_chunk[skip + bezier_steps:].
    #
    # Robustness: no EMA (the curve is the smoothing); if inference is slower
    # than the remaining chunk the loop BLOCKS for the in-flight result and
    # blends, never replaying the stale chunk from index 0.
    # ==================================================================
    elif args.inference_mode == "bezier":
        bezier_steps = args.bezier_steps
        sigma = args.bezier_sigma

        if bezier_steps < 2:
            raise ValueError("--bezier-steps must be >= 2 to compute future direction.")
        min_chunk_len = bezier_steps + 1  # need c−1, c, c+1 inside the new chunk
        if args.action_horizon < min_chunk_len:
            rospy.logwarn(
                f"[bezier] --action-horizon ({args.action_horizon}) < "
                f"bezier_steps+1 ({min_chunk_len}); "
                "short chunks will fall back to direct switch."
            )

        if args.smooth_alpha < 1.0:
            rospy.logwarn(
                "[bezier] --smooth-alpha=%.2f is ignored in bezier mode: the "
                "Bézier blend already provides C¹ continuity, and applying EMA "
                "on top would distort the curve and reintroduce lag.",
                args.smooth_alpha,
            )

        bezier = BezierBlendPolicy(raw_policy, sigma=sigma, bezier_steps=bezier_steps)

        def _bezier_switch(new_chunk: np.ndarray, skip: int = 0) -> np.ndarray:
            """Blend into *new_chunk* and return the remaining actions to run.

            Executes the Bézier transition samples (arms C¹-blended, grippers
            snappy) and returns the tail of the new chunk.  *skip* drops the
            stale prefix (frames that elapsed during inference) so the
            connection point stays ahead of the robot.  Falls back to a direct
            switch when there is no motion history yet or the chunk is too short
            to define the future tangent.  Mutates ``last_cmd`` and
            ``total_steps`` from the enclosing scope.
            """
            nonlocal last_cmd, total_steps
            new_chunk = np.asarray(new_chunk)
            if buffer is not None:
                buffer.record_infer_chunk(new_chunk, total_steps)

            # Cap skip so at least the connection point + its forward neighbour
            # remain inside the chunk.
            max_skip = len(new_chunk) - (bezier_steps + 1)
            skip = max(0, min(int(skip), max_skip))

            if not (bezier.has_history and len(new_chunk) >= min_chunk_len):
                if not bezier.has_history:
                    rospy.loginfo("[bezier] First transition – direct switch (no history).")
                else:
                    rospy.logwarn(
                        "[bezier] Chunk too short (%d < %d) – direct switch.",
                        len(new_chunk), min_chunk_len,
                    )
                return new_chunk

            try:
                blend, rest = bezier.compute_blend(new_chunk, skip=skip)
            except RuntimeError as exc:
                rospy.logwarn("[bezier] Blend failed (%s); direct switch.", exc)
                return new_chunk

            rospy.loginfo(
                f"[bezier] Blending {len(blend)} Bézier steps (σ={sigma}, "
                f"skip={skip}), {len(rest)} remaining in new chunk"
            )
            for b in blend:
                if rospy.is_shutdown() or total_steps >= args.max_steps:
                    break
                # No EMA: the Bézier curve is the smoothing.
                last_cmd = _execute_action(
                    b, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                    action_pub, args.dry_run,
                )
                bezier.record_position(last_cmd)
                if buffer is not None:
                    qpos = obs_provider.get_state()
                    if qpos is not None:
                        buffer.record_step(qpos, last_cmd, b)
                total_steps += 1
                rate.sleep()
            return rest

        # --- First chunk: synchronous inference ---
        obs = obs_provider.build_observation(prompt=args.prompt)
        if buffer is not None:
            buffer.record_obs(obs, 0)
        result = raw_policy.infer(obs)
        actions = np.asarray(result["actions"])
        chunk_len = len(actions)
        if chunk_len < args.action_horizon:
            rospy.logwarn(
                f"[bezier] Model output length ({chunk_len}) < "
                f"--action-horizon ({args.action_horizon}); "
                f"clamping to {chunk_len}."
            )
        rospy.loginfo(
            f"[bezier] First chunk: shape={actions.shape}, "
            f"sigma={sigma}, bezier_steps={bezier_steps}"
        )
        if buffer is not None:
            buffer.record_infer_chunk(actions, 0)

        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                # An empty tail can only appear if the model chunk length equals
                # bezier_steps exactly; re-infer synchronously to recover.
                if len(actions) == 0:
                    _obs = obs_provider.build_observation(prompt=args.prompt)
                    actions = np.asarray(raw_policy.infer(_obs)["actions"])
                    continue

                eff_horizon = min(args.action_horizon, len(actions))
                # Submit prefetch a few steps before chunk end so the new
                # chunk is ready when we finish the current one.
                prefetch_at = max(0, eff_horizon - bezier_steps - 2)
                prefetched = False
                switched = False

                for step_in_chunk, a in enumerate(actions[:eff_horizon]):
                    if rospy.is_shutdown() or total_steps >= args.max_steps:
                        break

                    if step_in_chunk == prefetch_at and not prefetched:
                        _pobs = obs_provider.build_observation(prompt=args.prompt)
                        if buffer is not None:
                            buffer.record_obs(_pobs, total_steps)
                        bezier.prefetch(_pobs, submit_step=total_steps)
                        prefetched = True

                    # No EMA: raw model action inside the chunk.
                    last_cmd = _execute_action(
                        a, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )
                    bezier.record_position(last_cmd)

                    if buffer is not None:
                        qpos = obs_provider.get_state()
                        if qpos is not None:
                            buffer.record_step(qpos, last_cmd, a)

                    total_steps += 1
                    rate.sleep()

                    # --- New chunk ready → blend immediately ---
                    if prefetched and bezier.result_ready():
                        _skip = bezier.elapsed_since_submit(total_steps)
                        actions = _bezier_switch(
                            np.asarray(bezier.result()["actions"]), skip=_skip,
                        )
                        switched = True
                        break

                if rospy.is_shutdown() or total_steps >= args.max_steps:
                    break

                if not prefetched:
                    # Chunk ended before the prefetch point (e.g. a very short
                    # tail): infer synchronously so we always advance.
                    _obs = obs_provider.build_observation(prompt=args.prompt)
                    if buffer is not None:
                        buffer.record_obs(_obs, total_steps)
                    actions = _bezier_switch(np.asarray(raw_policy.infer(_obs)["actions"]))
                    continue

                if not switched:
                    # BUG FIX: inference was slower than the remaining chunk.
                    # Block for the in-flight result and blend instead of
                    # replaying the stale chunk from index 0 (backward jump).
                    t_wait = time.time()
                    new_chunk = np.asarray(bezier.result()["actions"])
                    wait_ms = (time.time() - t_wait) * 1000
                    if wait_ms > 20.0:
                        rospy.logwarn(
                            "[bezier] Waited %.1fms for inference "
                            "(prefetch_at=%d). Increase --action-horizon "
                            "or decrease --max-hz.", wait_ms, prefetch_at,
                        )
                    _skip = bezier.elapsed_since_submit(total_steps)
                    actions = _bezier_switch(new_chunk, skip=_skip)

        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(
                        f"[record] Episode saved → {ep} ({buffer.num_steps} steps)"
                    )
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 5 – Streaming (continuous inference + exponential-decay blend)  [was Mode 4]
    # ==================================================================
    # The inference thread fires immediately after each result arrives.
    # Every execution step blends all in-window results:
    #   weight_k = exp(-decay_lambda * k),  k = current_step - obs_step
    # Fresher observations receive higher weight; stale results (k ≥ H)
    # are discarded automatically.
    # ==================================================================
    elif args.inference_mode == "streaming":
        streaming = StreamingPolicy(
            raw_policy,
            obs_provider,
            args.prompt,
            decay_lambda=args.decay_lambda,
        )
        streaming.start()
        if buffer is not None:
            streaming._on_new_chunk = lambda chunk, step: buffer.record_infer_chunk(chunk, step)
        rospy.loginfo(
            f"[streaming] decay_lambda={args.decay_lambda}, waiting for first result..."
        )
        streaming.wait_for_first_result()
        rospy.loginfo("[streaming] First result ready – starting execution.")
        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                streaming.set_step(total_steps)
                action = streaming.get_action(total_steps)
                if action is None:
                    rospy.logwarn_throttle(
                        1.0,
                        f"[streaming] No valid action at step {total_steps}, waiting...",
                    )
                    rate.sleep()
                    continue
                action_smooth = smoother.smooth(action)
                last_cmd = _execute_action(
                    action_smooth, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                    action_pub, args.dry_run,
                )
                if buffer is not None:
                    qpos = obs_provider.get_state()
                    if qpos is not None:
                        buffer.record_step(qpos, last_cmd, action)
                total_steps += 1
                rate.sleep()
        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            streaming.stop()
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(f"[record] Episode saved → {ep} ({buffer.num_steps} steps)")
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 6 – Interpolated (target-frame tracking + per-step accel check)
    # ==================================================================
    # ContinuousPolicy runs inference in the background without result
    # blending.  The execution loop maintains a target_frame (the next
    # predicted position to reach) and a step_sequence (remaining frames
    # from the current prediction chunk).
    #
    # Each physical step does exactly ONE of two things:
    #   • Constraints OK  → publish target_frame directly, then advance
    #                        target_frame to the next frame in step_sequence.
    #   • Constraints bad → publish ONE interpolation step 1/n_steps of the
    #                        way toward target_frame; target_frame unchanged.
    #
    # Whenever ContinuousPolicy delivers a new prediction the target_frame
    # and step_sequence are reset to that prediction's first frame and
    # remaining frames immediately, without any decay weighting or time
    # alignment.  This interruption may happen between any two steps.
    # ==================================================================
    elif args.inference_mode == "interpolated":
        cont_policy = ContinuousPolicy(raw_policy, obs_provider, args.prompt)
        cont_policy.start()
        rospy.loginfo(
            f"[interpolated] max_accel={args.max_accel} (rad/step)/step, "
            f"max_interp_steps={args.max_interp_steps}, "
            "waiting for first result..."
        )
        cont_policy.wait_for_first_result()
        rospy.loginfo("[interpolated] First result ready – starting execution.")

        last_gen, first_actions = cont_policy.poll()
        step_sequence: List[np.ndarray] = list(first_actions)
        target_frame: np.ndarray = np.asarray(step_sequence.pop(0), dtype=np.float32)
        prev_cmd: Optional[np.ndarray] = None

        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:

                # --- Check for a new prediction and reset target if so ---
                gen, new_actions = cont_policy.poll()
                if gen != last_gen:
                    last_gen = gen
                    step_sequence = list(new_actions)
                    target_frame = np.asarray(step_sequence.pop(0), dtype=np.float32)
                    rospy.logdebug(
                        "[interpolated] step=%d: new prediction, target reset",
                        total_steps,
                    )
                    if buffer is not None:
                        buffer.record_infer_chunk(new_actions, total_steps)

                # Smooth the target before sending; accel check still uses raw
                # target_frame so interpolation logic is not distorted.
                smoothed_frame = smoother.smooth(target_frame)

                # --- Acceleration check for this target frame ---
                n_steps = _compute_interp_steps(
                    smoothed_frame, last_cmd, prev_cmd,
                    args.max_accel, args.max_interp_steps,
                )

                # Capture model's intended target before any frame advance.
                step_model_action = target_frame

                if n_steps == 1:
                    # Velocity / acceleration within limits: execute smoothed frame.
                    prev_cmd = last_cmd
                    last_cmd = _execute_action(
                        smoothed_frame, last_cmd,
                        args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )
                    # Advance to the next predicted frame (if any remain).
                    if step_sequence:
                        target_frame = np.asarray(step_sequence.pop(0), dtype=np.float32)
                    # else: hold target_frame until the next prediction arrives.
                else:
                    # Acceleration too high: insert one interpolation step
                    # (1/n_steps of the way toward smoothed_frame) and re-check
                    # next iteration.  target_frame is not advanced.
                    rospy.logdebug(
                        "[interpolated] step=%d: inserting interp step (n=%d)",
                        total_steps, n_steps,
                    )
                    last_f32 = np.asarray(last_cmd, dtype=np.float32)
                    interp_a = last_f32 + (smoothed_frame - last_f32) / n_steps
                    prev_cmd = last_cmd
                    last_cmd = _execute_action(
                        interp_a, last_cmd,
                        args.max_arm_vel, args.max_gripper_vel,
                        action_pub, args.dry_run,
                    )

                if buffer is not None:
                    qpos = obs_provider.get_state()
                    if qpos is not None:
                        buffer.record_step(qpos, last_cmd, step_model_action)
                total_steps += 1
                rate.sleep()

        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            cont_policy.stop()
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(
                        f"[record] Episode saved → {ep} ({buffer.num_steps} steps)"
                    )
            rospy.loginfo(f"Stopped after {total_steps} steps.")

    # ==================================================================
    # Mode 7 – Replay (serve_replay.py companion)
    # ==================================================================
    # Executes actions loaded from an HDF5 episode by serve_replay.py.
    # Each infer() call sends four extra fields so the server can track
    # episode progress and compute recovery interpolations:
    #
    #   _replay_frame           int          current episode step
    #   _replay_recovering      bool         True during recovery phase
    #   _replay_current_state   float32[14]  arm state at recovery start
    #   _replay_recovery_frames int          steps to interpolate back to [0]
    #
    # Flow per episode:
    #   1. Send infer() calls with _replay_recovering=False until
    #      episode_step >= episode_length (from server metadata).
    #   2. One infer() call with _replay_recovering=True → server returns
    #      a full interpolation sequence back to frame 0.
    #   3. Execute recovery actions, reset episode_step=0, repeat.
    # ==================================================================
    elif args.inference_mode == "replay":
        episode_length: int = metadata.get("episode_length", args.max_steps)
        server_horizon: int = metadata.get("action_horizon", args.action_horizon)
        episode_step: int = 0
        recovering: bool = False

        rospy.loginfo(
            "[replay] episode_length=%d  action_horizon=%d  recovery_frames=%d",
            episode_length, server_horizon, args.recovery_frames,
        )

        try:
            while not rospy.is_shutdown() and total_steps < args.max_steps:
                recovering = episode_step >= episode_length

                # ---- Build base observation ----
                obs = obs_provider.build_observation(prompt=args.prompt)
                current_state = obs_provider.get_state()
                if current_state is None:
                    rospy.logwarn_throttle(2.0, "[replay] Joint state unavailable, retrying...")
                    rate.sleep()
                    continue

                # ---- Attach replay metadata ----
                obs["_replay_frame"] = episode_step
                obs["_replay_recovering"] = recovering
                obs["_replay_current_state"] = current_state.astype(np.float32)
                obs["_replay_recovery_frames"] = args.recovery_frames

                if buffer is not None and not recovering:
                    buffer.record_obs(obs, total_steps)

                result = raw_policy.infer(obs)
                actions = np.asarray(result["actions"])
                if buffer is not None and not recovering:
                    buffer.record_infer_chunk(actions, total_steps)

                if recovering:
                    # --------------------------------------------------
                    # Recovery phase: server returns full interpolation
                    # from current pose back to episode frame 0.
                    # Execute every step without re-querying the server.
                    # --------------------------------------------------
                    rospy.loginfo(
                        "[replay] Recovery: executing %d interpolation steps back to start.",
                        len(actions),
                    )
                    for a in actions:
                        if rospy.is_shutdown():
                            break
                        last_cmd = _execute_action(
                            a, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                            action_pub, args.dry_run,
                        )
                        total_steps += 1
                        rate.sleep()
                    episode_step = 0
                    rospy.loginfo("[replay] Recovery done — starting next episode repetition.")

                else:
                    # --------------------------------------------------
                    # Normal episode playback: execute one action chunk,
                    # stop early if the episode boundary is reached.
                    # --------------------------------------------------
                    for a in actions[:server_horizon]:
                        if rospy.is_shutdown() or episode_step >= episode_length:
                            break
                        a_smooth = smoother.smooth(a)
                        last_cmd = _execute_action(
                            a_smooth, last_cmd, args.max_arm_vel, args.max_gripper_vel,
                            action_pub, args.dry_run,
                        )
                        if buffer is not None:
                            qpos = obs_provider.get_state()
                            if qpos is not None:
                                buffer.record_step(qpos, last_cmd, a)
                        episode_step += 1
                        total_steps += 1
                        rate.sleep()

                    rospy.loginfo_throttle(
                        1.0,
                        "[replay] episode_step=%d/%d  total_steps=%d",
                        episode_step, episode_length, total_steps,
                    )

        except KeyboardInterrupt:
            rospy.loginfo("Interrupted by user.")
        finally:
            if buffer is not None:
                ep = buffer.save()
                if ep:
                    rospy.loginfo(f"[record] Episode saved → {ep} ({buffer.num_steps} steps)")
            rospy.loginfo(f"Stopped after {total_steps} steps.")


if __name__ == "__main__":
    main()
