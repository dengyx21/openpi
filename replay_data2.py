#coding=utf-8
"""回放采集的末端位姿 (已转欧拉角 + 追加夹爪) 数据控制双臂 Piper。

数据来源：`observations/end_pose`，形状 (T, 14)，读取四元数后转换为左臂
[x, y, z, roll, pitch, yaw, gripper]，后 7 维是右臂。夹爪信息从 `qpos` 中获取。

下发通道：
  - /puppet/pos_cmd_left   (piper_msgs/PosCmd)
  - /puppet/pos_cmd_right  (piper_msgs/PosCmd)

可选监听：
  - /puppet/arm_status_left / _right (piper_msgs/PiperStatusMsg) 做异常告警
"""
import os
import numpy as np
from scipy.spatial.transform import Rotation as R
import cv2
import h5py
import argparse
import rospy

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist

from piper_msgs.msg import PosCmd, PiperStatusMsg


def load_hdf5(dataset_dir, dataset_name):
    dataset_path = os.path.join(dataset_dir, dataset_name + '.hdf5')
    if not os.path.isfile(dataset_path):
        print('Dataset does not exist at\n{}\n'.format(dataset_path))
        exit(1)

    with h5py.File(dataset_path, 'r') as root:
        obs_group = root['/observations']
        if 'end_pose' not in obs_group.keys():
            print("error: 'observations/end_pose' not found in {}".format(dataset_path))
            exit(1)
        end_pose_quat = obs_group['end_pose'][()]
        qpos = obs_group['qpos'][()]

        # 将四元数转化为欧拉角，并从 qpos 中补上夹爪的信息
        end_pose = np.zeros_like(end_pose_quat)
        N = end_pose_quat.shape[0]
        for i in range(N):
            # Left arm
            lx, ly, lz, lqx, lqy, lqz, lqw = end_pose_quat[i, 0:7]
            l_euler = R.from_quat([lqx, lqy, lqz, lqw]).as_euler('xyz', degrees=False)
            lgripper = qpos[i, 6]
            end_pose[i, 0:7] = [lx, ly, lz, l_euler[0], l_euler[1], l_euler[2], lgripper]
            
            # Right arm
            rx, ry, rz, rqx, rqy, rqz, rqw = end_pose_quat[i, 7:14]
            r_euler = R.from_quat([rqx, rqy, rqz, rqw]).as_euler('xyz', degrees=False)
            rgripper = qpos[i, 13]
            end_pose[i, 7:14] = [rx, ry, rz, r_euler[0], r_euler[1], r_euler[2], rgripper]

        base_action = root['/base_action'][()] if '/base_action' in root else None
        compressed = root.attrs.get('compress', False)

        image_dict = {}
        for cam_name in obs_group['images'].keys():
            image_dict[cam_name] = obs_group['images'][cam_name][()]

        compress_len = root['/compress_len'][()] if compressed and '/compress_len' in root else None

    if compressed and compress_len is not None:
        for cam_id, cam_name in enumerate(list(image_dict.keys())):
            padded_list = image_dict[cam_name]
            out = []
            for frame_id, padded in enumerate(padded_list):
                _ = int(compress_len[cam_id, frame_id])
                img = cv2.imdecode(padded, 1)
                out.append(img)
            image_dict[cam_name] = out

    return end_pose, base_action, image_dict


def make_pos_cmd(pose7):
    msg = PosCmd()
    msg.x       = float(pose7[0])
    msg.y       = float(pose7[1])
    msg.z       = float(pose7[2])
    msg.roll    = float(pose7[3])
    msg.pitch   = float(pose7[4])
    msg.yaw     = float(pose7[5])
    msg.gripper = float(pose7[6])
    msg.mode1   = 0
    msg.mode2   = 0
    return msg


class CurrentPoseListener:
    """订阅从臂当前末端位姿 (PosCmd 欧拉版)，用于 goto_first_pose 的起点。"""

    def __init__(self, topic_left, topic_right):
        self.left = None
        self.right = None
        rospy.Subscriber(topic_left,  PosCmd, self._cb_l, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(topic_right, PosCmd, self._cb_r, queue_size=10, tcp_nodelay=True)

    def _cb_l(self, m): self.left = m
    def _cb_r(self, m): self.right = m

    @staticmethod
    def _to_vec(m):
        return np.array([m.x, m.y, m.z, m.roll, m.pitch, m.yaw, m.gripper], dtype=np.float64)

    def wait(self, timeout=3.0):
        t0 = rospy.get_time()
        rate = rospy.Rate(50)
        while not rospy.is_shutdown():
            if self.left is not None and self.right is not None:
                return self._to_vec(self.left), self._to_vec(self.right)
            if rospy.get_time() - t0 > timeout:
                return None, None
            rate.sleep()
        return None, None


class StatusMonitor:
    """订阅双臂状态，异常时打印告警（非阻塞）。"""
    NORMAL_STATES = {0x00, 0x0B, 0x0C, 0x0D}  # 正常/示教记录/执行/暂停，视作可接受

    def __init__(self, topic_left, topic_right, enable=True):
        self.status_left = None
        self.status_right = None
        if enable:
            rospy.Subscriber(topic_left,  PiperStatusMsg, self._cb_l, queue_size=10, tcp_nodelay=True)
            rospy.Subscriber(topic_right, PiperStatusMsg, self._cb_r, queue_size=10, tcp_nodelay=True)

    def _cb_l(self, m): self.status_left = m
    def _cb_r(self, m): self.status_right = m

    def check(self):
        for side, s in (('left', self.status_left), ('right', self.status_right)):
            if s is None:
                continue
            if s.arm_status not in self.NORMAL_STATES:
                rospy.logwarn_throttle(
                    1.0,
                    "{} arm_status=0x{:02X} err_code={} mode={} motion={}".format(
                        side, s.arm_status, s.err_code, s.mode_feedback, s.motion_status))


def publish_image(bridge, publisher, img, swap_rb):
    if img is None:
        return
    if swap_rb:
        img = img[:, :, [2, 1, 0]]
    publisher.publish(bridge.cv2_to_imgmsg(img, 'bgr8'))


def main(args):
    rospy.init_node('replay_node2') 
    bridge = CvBridge()

    img_front_pub = rospy.Publisher(args.img_front_topic, Image, queue_size=10)
    img_left_pub  = rospy.Publisher(args.img_left_topic,  Image, queue_size=10)
    img_right_pub = rospy.Publisher(args.img_right_topic, Image, queue_size=10)

    pos_cmd_left_pub  = rospy.Publisher(args.pos_cmd_left_topic,  PosCmd, queue_size=10)
    pos_cmd_right_pub = rospy.Publisher(args.pos_cmd_right_topic, PosCmd, queue_size=10)

    base_pub = rospy.Publisher(args.robot_base_topic, Twist, queue_size=10)
    twist_msg = Twist()

    monitor = StatusMonitor(args.arm_status_left_topic,
                            args.arm_status_right_topic,
                            enable=not args.no_status_check)

    cur_pose = CurrentPoseListener(args.end_pose_left_topic, args.end_pose_right_topic)

    dataset_name = 'episode_{}'.format(args.episode_idx)
    end_pose, base_action, image_dicts = load_hdf5(
        os.path.join(args.dataset_dir, args.task_name), dataset_name)
    cam_names = list(image_dicts.keys())
    N = len(end_pose)
    print('[replay2] episode={} frames={} cameras={}'.format(args.episode_idx, N, cam_names))
    print('[replay2] first left pose:  {}'.format(np.round(end_pose[0][:7], 4)))
    print('[replay2] first right pose: {}'.format(np.round(end_pose[0][7:], 4)))

    if args.startup_wait > 0:
        rospy.loginfo('[replay2] waiting %.2fs for receivers to start...', args.startup_wait)
        rospy.sleep(args.startup_wait)

    # ---- 平滑过渡到第一帧 (可选) ----
    first_left  = end_pose[0][0:7].astype(np.float64)
    first_right = end_pose[0][7:14].astype(np.float64)
    if args.goto_first_pose:
        rospy.loginfo('[replay2] goto_first_pose: waiting current pose...')
        cur_l, cur_r = cur_pose.wait(timeout=args.goto_wait_timeout)
        if cur_l is None or cur_r is None:
            rospy.logwarn("[replay2] 未收到当前末端位姿 (%s / %s)，跳过平滑起始。"
                          " 建议检查 --end_pose_left_topic/--end_pose_right_topic，或加 --no_goto_first_pose",
                          args.end_pose_left_topic, args.end_pose_right_topic)
        else:
            steps = max(2, int(args.goto_steps))
            duration = max(0.1, float(args.goto_duration))
            rate_goto = rospy.Rate(steps / duration)
            rospy.loginfo('[replay2] goto_first_pose: %d steps over %.2fs', steps, duration)
            rospy.loginfo('  from L=%s', np.round(cur_l, 4))
            rospy.loginfo('  to   L=%s', np.round(first_left, 4))
            rospy.loginfo('  from R=%s', np.round(cur_r, 4))
            rospy.loginfo('  to   R=%s', np.round(first_right, 4))
            left_seq  = np.linspace(cur_l, first_left,  steps + 1)[1:]
            right_seq = np.linspace(cur_r, first_right, steps + 1)[1:]
            for l7, r7 in zip(left_seq, right_seq):
                if rospy.is_shutdown():
                    break
                pos_cmd_left_pub.publish(make_pos_cmd(l7))
                pos_cmd_right_pub.publish(make_pos_cmd(r7))
                monitor.check()
                rate_goto.sleep()
            if args.goto_settle > 0:
                rospy.sleep(args.goto_settle)

    interp = max(1, int(args.interp_steps))
    outer_rate = rospy.Rate(args.frame_rate)                  # 每条原始帧之间的节奏
    inner_rate = rospy.Rate(args.frame_rate * interp)         # 插值内部的节奏

    prev_left  = end_pose[0][0:7].astype(np.float64).copy()
    prev_right = end_pose[0][7:14].astype(np.float64).copy()

    i = 0
    while (not rospy.is_shutdown()) and (i < N):
        left_target  = end_pose[i][0:7].astype(np.float64)
        right_target = end_pose[i][7:14].astype(np.float64)

        print('[replay2] i={} L={} R={}'.format(
            i, np.round(left_target, 4), np.round(right_target, 4)))

        if interp > 1 and i > 0:
            left_seq  = np.linspace(prev_left,  left_target,  interp + 1)[1:]
            right_seq = np.linspace(prev_right, right_target, interp + 1)[1:]
            for l7, r7 in zip(left_seq, right_seq):
                if rospy.is_shutdown():
                    break
                pos_cmd_left_pub.publish(make_pos_cmd(l7))
                pos_cmd_right_pub.publish(make_pos_cmd(r7))
                monitor.check()
                inner_rate.sleep()
        else:
            pos_cmd_left_pub.publish(make_pos_cmd(left_target))
            pos_cmd_right_pub.publish(make_pos_cmd(right_target))
            monitor.check()

        if not args.only_pub_pose:
            swap = not args.bgr
            if len(cam_names) >= 1:
                publish_image(bridge, img_front_pub, image_dicts[cam_names[0]][i], swap)
            if len(cam_names) >= 2:
                publish_image(bridge, img_left_pub, image_dicts[cam_names[1]][i], swap)
            if len(cam_names) >= 3:
                publish_image(bridge, img_right_pub, image_dicts[cam_names[2]][i], swap)

            if args.use_robot_base and base_action is not None:
                twist_msg.linear.x  = float(base_action[i][0])
                twist_msg.angular.z = float(base_action[i][1])
                base_pub.publish(twist_msg)

        prev_left  = left_target.copy()
        prev_right = right_target.copy()

        if interp <= 1:
            outer_rate.sleep()
        i += 1

    print('[replay2] done.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir', type=str, required=True, help='Dataset dir (包含 task_name 子目录).')
    parser.add_argument('--task_name',   type=str, default='aloha_mobile_dummy')
    parser.add_argument('--episode_idx', type=int, default=0)

    parser.add_argument('--img_front_topic', type=str, default='/camera_f/color/image_raw')
    parser.add_argument('--img_left_topic',  type=str, default='/camera_l/color/image_raw')
    parser.add_argument('--img_right_topic', type=str, default='/camera_r/color/image_raw')

    parser.add_argument('--pos_cmd_left_topic',  type=str, default='/puppet/pos_cmd_left')
    parser.add_argument('--pos_cmd_right_topic', type=str, default='/puppet/pos_cmd_right')

    parser.add_argument('--arm_status_left_topic',  type=str, default='/puppet/arm_status_left')
    parser.add_argument('--arm_status_right_topic', type=str, default='/puppet/arm_status_right')
    parser.add_argument('--no_status_check', action='store_true', help='关闭臂状态监听与告警')

    parser.add_argument('--end_pose_left_topic',  type=str, default='/puppet/end_pose_euler_left',
                        help='当前末端位姿话题 (用于 goto_first_pose 起点)')
    parser.add_argument('--end_pose_right_topic', type=str, default='/puppet/end_pose_euler_right')

    parser.add_argument('--goto_first_pose', action='store_true',
                        help='主回放前，从当前位姿平滑插值到 end_pose[0]，避免一步跳到远处触发限位')
    parser.add_argument('--goto_steps', type=int, default=60,
                        help='goto_first_pose 的插值步数')
    parser.add_argument('--goto_duration', type=float, default=3.0,
                        help='goto_first_pose 的总时长 (秒)')
    parser.add_argument('--goto_settle', type=float, default=0.3,
                        help='到达第一帧后再等待的秒数，让伺服稳定再开始回放')
    parser.add_argument('--goto_wait_timeout', type=float, default=3.0,
                        help='等待收到当前位姿的最长时间 (秒)')

    parser.add_argument('--robot_base_topic', type=str, default='/cmd_vel')
    parser.add_argument('--use_robot_base',   action='store_true')

    parser.add_argument('--frame_rate',   type=int, default=30, help='原始采集帧率 / 回放节拍')
    parser.add_argument('--interp_steps', type=int, default=5,
                        help='相邻两帧末端位姿之间线性插值步数，>=1；默认 5，越大越平滑')
    parser.add_argument('--startup_wait', type=float, default=1.0,
                        help='节点启动后等待订阅链路建立的秒数')

    parser.add_argument('--only_pub_pose', action='store_true', help='只下发末端位姿，跳过图像与底盘回放')
    parser.add_argument('--bgr', action='store_true', help='HDF5 内图像已是 BGR，不做 R/B 通道交换')

    args = parser.parse_args()
    main(args)

# 示例:
# source /home/agilex/cobot_magic/Piper_ros_private-ros-noetic/devel/setup.bash
# python replay_data2.py --dataset_dir ~/dyx --task_name aloha_mobile_dummy --episode_idx 101 --interp_steps 5
