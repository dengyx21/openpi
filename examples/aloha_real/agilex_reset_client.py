#!/usr/bin/env python3
"""Move the AgileX (Piper) bimanual arms to a safe home pose via linear interpolation.

Mirrors the reset logic of `~/cobot_magic/aloha-devel/act/inference.py`
(`puppet_arm_publish_linear`).

Usage (system Python 3.8, with ROS Noetic sourced):

  # Default: go to AgileX home pose (left0/right0).
  python3 examples/aloha_real/agilex_reset_client.py

  # Close grippers as well (left1/right1 from AgileX inference.py).
  python3 examples/aloha_real/agilex_reset_client.py --pose closed

  # Custom number of interpolation steps and rate.
  python3 examples/aloha_real/agilex_reset_client.py --num-steps 200 --hz 100

Prerequisites:
  * CAN modules active (can_left / can_right).
  * `roslaunch piper start_slave_aloha.launch mode:=1 auto_enable:=true` running.
"""

import argparse
import threading
import time
from typing import List, Optional

import numpy as np
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import Header

# AgileX canonical reset poses (verbatim from cobot_magic/aloha-devel/act/inference.py).
# 7-D each: 6 arm joints (rad) + gripper (sentinel; piper slave node clamps to [0, 0.08]m).
POSES = {
    # Arms folded / gripper fully open (sentinel 3.5578 -> clamped to 80mm).
    "open": {
        "left": [-0.00133514404296875, 0.00209808349609375, 0.01583099365234375,
                 -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, 3.557830810546875],
        "right": [-0.00133514404296875, 0.00438690185546875, 0.034523963928222656,
                  -0.053597450256347656, -0.00476837158203125, -0.00209808349609375, 3.557830810546875],
    },
    # Arms folded / gripper closed (sentinel -0.339 -> clamped to 0mm).
    "closed": {
        "left": [-0.00133514404296875, 0.00209808349609375, 0.01583099365234375,
                 -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, -0.3393220901489258],
        "right": [-0.00133514404296875, 0.00247955322265625, 0.01583099365234375,
                  -0.032616615295410156, -0.00286102294921875, 0.00095367431640625, -0.3397035598754883],
    },
    # All-zero arm joints, gripper open.
    "zero": {
        "left": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08],
        "right": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.08],
    },
    # Task start pose captured from /puppet/joint_{left,right} (gripper closed).
    "start": {
        # "left": [0.009123212, -0.00401212, -0.504794472, 0.098453936, 1.09731482, -0.1556877, 0.0008],
        "left": [-0.027177752000000003, 0.004238892, -0.49984037600000003, 0.09711074800000001, 1.080272032, -0.13154520400000003, 0.0996],
        # "right": [-0.10326848000000001, 0.0027387080000000003, -0.49401408, 0.02163056, 1.073207212, 0.011914252000000002, 0.0994],
        # "right": [0.06286817600000001, 0.003366692, -0.49996248400000004, 0.037399936, 1.06992774, 0.024822812000000003, -0.0024],
        "right": [0.032690056, 0.002581712, -0.49563637200000005, 0.015612380000000002, 1.069892852, -0.07439866, 0.0994],
    },
}

JOINT_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]


class JointStateLatest:
    def __init__(self):
        self._lock = threading.Lock()
        self._value: Optional[List[float]] = None

    def set(self, value: List[float]):
        with self._lock:
            self._value = value

    def get(self) -> Optional[List[float]]:
        with self._lock:
            return None if self._value is None else list(self._value)


def wait_current_pose(left: JointStateLatest, right: JointStateLatest, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline and not rospy.is_shutdown():
        lp = left.get()
        rp = right.get()
        if lp is not None and rp is not None and len(lp) >= 7 and len(rp) >= 7:
            return lp[:7], rp[:7]
        time.sleep(0.05)
    raise RuntimeError("Timed out waiting for /puppet/joint_left and /puppet/joint_right.")


def publish_linear(pub_left, pub_right, current_left, current_right,
                   target_left, target_right, num_steps: int, hz: float):
    """Linear interpolation from current to target, publishing JointState at `hz` for `num_steps`."""
    rate = rospy.Rate(hz)
    traj_left = np.linspace(current_left, target_left, num_steps)
    traj_right = np.linspace(current_right, target_right, num_steps)
    for i in range(num_steps):
        if rospy.is_shutdown():
            return
        # Keep gripper at the *target* value during the whole motion (AgileX convention).
        tl = list(traj_left[i])
        tr = list(traj_right[i])
        tl[-1] = target_left[-1]
        tr[-1] = target_right[-1]

        now = rospy.Time.now()
        msg = JointState()
        msg.header = Header(stamp=now)
        msg.name = JOINT_NAMES
        msg.position = tl
        pub_left.publish(msg)

        msg2 = JointState()
        msg2.header = Header(stamp=now)
        msg2.name = JOINT_NAMES
        msg2.position = tr
        pub_right.publish(msg2)

        rate.sleep()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", choices=sorted(POSES.keys()), default="open",
                        help="Target home pose. Default: 'open'.")
    parser.add_argument("--num-steps", type=int, default=200,
                        help="Number of interpolation steps. Default: 200.")
    parser.add_argument("--hz", type=float, default=200.0,
                        help="Publish rate in Hz. Default: 200.")
    parser.add_argument("--left", nargs=7, type=float, default=None,
                        metavar=("J0", "J1", "J2", "J3", "J4", "J5", "GRIP"),
                        help="Override left target (7 floats).")
    parser.add_argument("--right", nargs=7, type=float, default=None,
                        metavar=("J0", "J1", "J2", "J3", "J4", "J5", "GRIP"),
                        help="Override right target (7 floats).")
    args = parser.parse_args()

    target_left = args.left if args.left is not None else POSES[args.pose]["left"]
    target_right = args.right if args.right is not None else POSES[args.pose]["right"]

    rospy.init_node("agilex_reset_client", anonymous=True)
    rospy.loginfo("Resetting Piper bimanual arms to '%s' pose...", args.pose)
    rospy.loginfo("Left target : %s", target_left)
    rospy.loginfo("Right target: %s", target_right)

    left_holder = JointStateLatest()
    right_holder = JointStateLatest()

    rospy.Subscriber("/puppet/joint_left", JointState,
                     lambda m: left_holder.set(list(m.position)),
                     queue_size=1, tcp_nodelay=True)
    rospy.Subscriber("/puppet/joint_right", JointState,
                     lambda m: right_holder.set(list(m.position)),
                     queue_size=1, tcp_nodelay=True)

    pub_left = rospy.Publisher("/master/joint_left", JointState, queue_size=10, tcp_nodelay=True)
    pub_right = rospy.Publisher("/master/joint_right", JointState, queue_size=10, tcp_nodelay=True)

    rospy.loginfo("Waiting for current pose feedback...")
    cur_left, cur_right = wait_current_pose(left_holder, right_holder)
    rospy.loginfo("Current left : %s", cur_left)
    rospy.loginfo("Current right: %s", cur_right)

    # Brief delay to let publishers connect to subscribers.
    time.sleep(0.5)

    publish_linear(pub_left, pub_right, cur_left, cur_right,
                   target_left, target_right, args.num_steps, args.hz)

    # Hold the target for a moment so the controller settles.
    end = time.time() + 1.0
    rate = rospy.Rate(args.hz)
    while time.time() < end and not rospy.is_shutdown():
        now = rospy.Time.now()
        msg = JointState(header=Header(stamp=now), name=JOINT_NAMES, position=target_left)
        pub_left.publish(msg)
        msg2 = JointState(header=Header(stamp=now), name=JOINT_NAMES, position=target_right)
        pub_right.publish(msg2)
        rate.sleep()

    rospy.loginfo("Reset complete.")


if __name__ == "__main__":
    main()
