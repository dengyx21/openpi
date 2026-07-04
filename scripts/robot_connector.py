#!/usr/bin/env python3
# ============================================================================
# 真机连接器 — 部署在真机电脑上
#
# 主动连接训练机的 ActionServer，然后循环:
#   读硬件观测 → 发给训练机 → 收动作 → 执行 → 读观测 → ...
#
# 网络环境: 真机能连训练机，但训练机连不上真机 (NAT/防火墙)
#
# 用法:
#   python robot_connector.py --server 192.168.1.50:5555
#
# 你需要修改的部分: _RobotInterface 类 (硬件驱动)
# ============================================================================

import argparse
import socket
import struct
import time
import traceback

import msgpack
import numpy as np


# ============================================================================
# 硬件接口 — 你需要根据真机修改此部分
# ============================================================================

class _RobotInterface:
    """双臂 + 三相机硬件驱动 (占位实现，需要替换为真实SDK调用).

    配置:
      - 左臂: 7 关节角
      - 右臂: 7 关节角
      - 主相机 (main): 场景相机
      - 左腕相机 (left_wrist), 右腕相机 (right_wrist)

    动作: 14维 = [左臂7关节, 右臂7关节] 绝对关节角 (rad)
    """

    def __init__(self, image_size=(224, 224)):
        self._image_size = tuple(image_size)
        self._current_joints = np.zeros(14, dtype=np.float32)

    def connect(self):
        """初始化硬件."""
        # TODO: 替换为真实初始化
        print("[Robot] 双臂+三相机已连接 (占位)")

    def disconnect(self):
        """断开硬件."""
        print("[Robot] 已断开")

    def move_joints(self, target_joints_14):
        """执行 14 维绝对关节角.

        target_joints_14[:7]  = 左臂 7 关节角
        target_joints_14[7:] = 右臂 7 关节角
        """
        # TODO: 替换为真实 SDK 调用
        left = target_joints_14[:7]
        right = target_joints_14[7:]
        print(f"  [Robot] move: 左={np.round(left,3)} 右={np.round(right,3)}")
        self._current_joints = target_joints_14.copy()
        self._sleep(0.3)

    def get_state(self):
        """读取双臂当前状态 (14维)."""
        # TODO: 替换为真实读取
        return {
            "left_joint_positions": self._current_joints[:7].copy(),
            "left_gripper": np.array([0.0], dtype=np.float32),
            "right_joint_positions": self._current_joints[7:14].copy(),
            "right_gripper": np.array([0.0], dtype=np.float32),
        }

    def get_frames(self):
        """读取三相机图像.

        Returns:
            {"main": array(H,W,3), "left_wrist": array(H,W,3), "right_wrist": array(H,W,3)}
            均为 uint8
        """
        # TODO: 替换为真实相机读取
        h, w = self._image_size
        return {
            "main": np.zeros((h, w, 3), dtype=np.uint8),
            "left_wrist": np.zeros((h, w, 3), dtype=np.uint8),
            "right_wrist": np.zeros((h, w, 3), dtype=np.uint8),
        }

    def get_observation(self):
        """读取完整观测."""
        return {
            "state": self.get_state(),
            "frames": self.get_frames(),
            "image_shape": list(self._image_size),
        }

    def _sleep(self, sec):
        time.sleep(sec)


# ============================================================================
# TCP 客户端 — 连训练机，不需要修改
# ============================================================================

class RobotConnector:
    """连接训练机 ActionServer，收发观测/动作."""

    def __init__(self, server_host, server_port, robot=None):
        self._host = server_host
        self._port = server_port
        self._robot = robot or _RobotInterface()
        self._sock = None
        self._step = 0

    def run(self):
        """主循环: 连训练机 → 采集+执行循环."""
        self._robot.connect()
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(10)
            print(f"[Connector] 连接训练机 {self._host}:{self._port} ...")
            self._sock.connect((self._host, self._port))
            print("[Connector] 已连接，开始循环\n")
            self._loop()
        except (socket.timeout, ConnectionRefusedError, OSError) as e:
            print(f"[Connector] 连接失败: {e}")
        finally:
            if self._sock:
                self._sock.close()
            self._robot.disconnect()

    def _loop(self):
        while True:
            # 1. 读硬件观测
            obs = self._robot.get_observation()

            # 2. 发给训练机
            self._send_msg(obs)

            # 3. 收动作
            msg = self._recv_msg(timeout=60)
            if msg is None:
                print("[Connector] 训练机断开")
                break
            action = np.asarray(msg["action"], dtype=np.float32).flatten()
            self._step += 1

            print(f"[Step {self._step}] 收到action: {np.round(action, 3)}")

            # 4. 执行动作
            self._robot.move_joints(action)

    # --- TCP helpers ---

    def _recv_msg(self, timeout=10):
        self._sock.settimeout(timeout)
        header = self._recv_exact(4)
        if header is None:
            return None
        length = struct.unpack(">I", header)[0]
        if length <= 0 or length > 100 * 1024 * 1024:
            return None
        data = self._recv_exact(length)
        return msgpack.unpackb(data) if data else None

    def _recv_exact(self, n):
        buf = bytearray(n)
        view = memoryview(buf)
        received = 0
        while received < n:
            try:
                nb = self._sock.recv_into(view[received:], n - received)
            except socket.timeout:
                return None
            if nb == 0:
                return None
            received += nb
        return bytes(buf)

    def _send_msg(self, payload):
        data = msgpack.packb(payload)
        self._sock.sendall(struct.pack(">I", len(data)) + data)


# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="真机连接器 — 部署在真机电脑，主动连接训练机",
        epilog="示例: python robot_connector.py --server 192.168.1.50:5555",
    )
    parser.add_argument("--server", default="127.0.0.1:5555",
                        help="训练机地址 (host:port)")
    args = parser.parse_args()
    host, _, port_str = args.server.partition(":")
    port = int(port_str) if port_str else 5555
    RobotConnector(server_host=host, server_port=port).run()
