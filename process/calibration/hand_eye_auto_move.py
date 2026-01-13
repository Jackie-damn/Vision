"""
手眼标定自动化移动控制程序

功能：
1. 控制GCR机械臂自动移动到多个预定义的标定位姿
2. 覆盖不同的距离、角度和旋转，确保标定数据多样性
3. 与 hand_eye_calibration.py 协同工作

使用方法：
1. 先手动将机械臂移动到能看到标定板的"基准位置"
2. 运行本程序，自动采集该位置作为基准
3. 程序会自动生成多个标定位姿并依次移动
4. 每个位姿停留等待用户确认后继续

【重要警告】
- 运行前请确保机械臂周围无障碍物
- 首次使用建议用低速度测试
- 确保急停按钮可用
"""

import socket
import time
import json
import numpy as np
from datetime import datetime

# ================= 配置区域 =================
# 机械臂连接配置
ARM_IP = "192.168.1.10"
ARM_PORT = 2000

# 移动参数
MOVE_SPEED = 15          # 移动速度百分比 (建议10-30)
MOVE_ACC = 15            # 加速度百分比
WAIT_TIME_AFTER_MOVE = 1.5  # 移动后等待稳定时间(秒)

# 标定位姿生成参数
# 基于笛卡尔坐标的偏移量 (mm, 度)
DISTANCE_OFFSETS = [-80, 0, 80]        # Z方向(距离)偏移: 近、中、远
X_OFFSETS = [-60, 0, 60]               # X方向偏移: 左、中、右
Y_OFFSETS = [-40, 0, 40]               # Y方向偏移: 上、中、下
RX_OFFSETS = [-15, 0, 15]              # 绕X轴旋转偏移(度): 俯仰
RY_OFFSETS = [-15, 0, 15]              # 绕Y轴旋转偏移(度): 偏转
RZ_OFFSETS = [-20, 0, 20]              # 绕Z轴旋转偏移(度): 滚转

# 采样策略: 从上述偏移中选择组合生成位姿
# ===========================================


class ArmController:
    """GCR机械臂控制器"""
    
    def __init__(self, ip, port):
        self.ip = ip
        self.port = port
        self.sock = None
        self.connected = False
    
    def connect(self):
        """连接机械臂"""
        print(f"\n正在连接机械臂 {self.ip}:{self.port}...")
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(5.0)
            self.sock.connect((self.ip, self.port))
            self.connected = True
            print("连接成功!")
            return True
        except Exception as e:
            print(f"连接失败: {e}")
            return False
    
    def disconnect(self):
        """断开连接"""
        if self.sock:
            self.sock.close()
            self.connected = False
            print("已断开连接")
    
    def send_command(self, command, wait_time=0.5):
        """发送命令并接收响应"""
        if not self.connected:
            return None
        
        try:
            self.sock.sendall(command.encode('utf-8'))
            time.sleep(wait_time)
            self.sock.settimeout(2.0)
            response = self.sock.recv(1024).decode('utf-8').strip()
            return response
        except socket.timeout:
            return None
        except Exception as e:
            print(f"发送命令失败: {e}")
            return None
    
    def send_script(self, script_content):
        """发送脚本指令"""
        if not self.connected:
            return False
        
        try:
            # 发送开始标识符
            self.sock.sendall(b'<start>')
            time.sleep(0.1)
            try:
                self.sock.recv(1024)
            except:
                pass
            
            # 发送脚本内容
            self.sock.sendall(script_content.encode('utf-8'))
            time.sleep(0.1)
            
            # 发送结束标识符
            self.sock.sendall(b'<end>')
            time.sleep(0.1)
            
            return True
        except Exception as e:
            print(f"发送脚本失败: {e}")
            return False
    
    def login(self):
        """登录机械臂"""
        print("正在登录...")
        response = self.send_command("login", 2.0)
        if response:
            if "Login success" in response or "Already login" in response:
                print("登录成功")
                return True
        print("等待登录完成...")
        time.sleep(3)
        return True
    
    def set_speed(self, speed_percent):
        """设置速度"""
        response = self.send_command(f"speed({speed_percent})")
        print(f"速度设置为 {speed_percent}%")
        return response
    
    def get_current_pose(self):
        """
        获取当前位姿
        返回: (x, y, z, rx, ry, rz) 或 None
        """
        response = self.send_command("status")
        if response:
            values = response.split(';')
            if len(values) >= 6:
                try:
                    pose = [float(values[i]) for i in range(6)]
                    return tuple(pose)
                except:
                    pass
        return None
    
    def get_current_joints(self):
        """
        获取当前关节角度
        返回: (j1, j2, j3, j4, j5, j6) 或 None
        """
        response = self.send_command("status")
        if response:
            values = response.split(';')
            if len(values) >= 12:
                try:
                    joints = [float(values[i]) for i in range(6, 12)]
                    return tuple(joints)
                except:
                    pass
        return None
    
    def move_to_pose(self, x, y, z, rx, ry, rz, speed=None, acc=None, blocking=True):
        """
        移动到指定笛卡尔位姿
        使用movel直线运动
        """
        if speed is None:
            speed = MOVE_SPEED
        if acc is None:
            acc = MOVE_ACC
        
        script = f"movel([{x:.2f},{y:.2f},{z:.2f},{rx:.3f},{ry:.3f},{rz:.3f}], {speed}, {acc}, -1);"
        print(f"  移动到: [{x:.1f}, {y:.1f}, {z:.1f}, {rx:.1f}°, {ry:.1f}°, {rz:.1f}°]")
        
        self.send_script(script)
        
        if blocking:
            self._wait_for_motion_complete()
        
        return True
    
    def move_to_joints(self, j1, j2, j3, j4, j5, j6, speed=None, acc=None, blocking=True):
        """
        移动到指定关节角度
        使用movej关节运动
        """
        if speed is None:
            speed = MOVE_SPEED
        if acc is None:
            acc = MOVE_ACC
        
        script = f"movej([{j1:.2f},{j2:.2f},{j3:.2f},{j4:.2f},{j5:.2f},{j6:.2f}], {speed}, {acc}, -1);"
        print(f"  关节移动: [{j1:.1f}, {j2:.1f}, {j3:.1f}, {j4:.1f}, {j5:.1f}, {j6:.1f}]")
        
        self.send_script(script)
        
        if blocking:
            self._wait_for_motion_complete()
        
        return True
    
    def _wait_for_motion_complete(self, timeout=60):
        """等待运动完成"""
        start_time = time.time()
        while time.time() - start_time < timeout:
            try:
                self.sock.settimeout(1.0)
                msg = self.sock.recv(1024).decode('utf-8').strip()
                if msg:
                    if "Script finish" in msg:
                        time.sleep(WAIT_TIME_AFTER_MOVE)  # 等待稳定
                        return True
                    elif "error" in msg.lower():
                        print(f"  运动错误: {msg}")
                        return False
            except socket.timeout:
                pass
        print("  运动超时")
        return False
    
    def stop(self):
        """停止运动"""
        self.send_command("stop")
        print("已发送停止命令")


def generate_calibration_poses(base_pose):
    """
    基于基准位姿生成一系列标定位姿
    
    策略：
    1. 覆盖不同距离（Z方向）
    2. 覆盖不同水平位置（X, Y方向）
    3. 覆盖不同角度（Rx, Ry, Rz旋转）
    4. 确保位姿多样性但不过于极端
    """
    x0, y0, z0, rx0, ry0, rz0 = base_pose
    poses = []
    
    # 位姿生成策略：选择有代表性的组合
    # 避免生成过多相似的位姿
    
    pose_configs = [
        # (dx, dy, dz, drx, dry, drz) - 相对于基准的偏移
        # 1. 基准位置
        (0, 0, 0, 0, 0, 0),
        
        # 2. 距离变化 (近、远)
        (0, 0, -80, 0, 0, 0),   # 靠近
        (0, 0, 80, 0, 0, 0),    # 远离
        
        # 3. 左右移动
        (-60, 0, 0, 0, 0, 0),   # 左
        (60, 0, 0, 0, 0, 0),    # 右
        
        # 4. 上下移动
        (0, -40, 0, 0, 0, 0),   # 上
        (0, 40, 0, 0, 0, 0),    # 下
        
        # 5. 俯仰角度变化
        (0, 0, 0, -15, 0, 0),   # 俯
        (0, 0, 0, 15, 0, 0),    # 仰
        
        # 6. 偏转角度变化
        (0, 0, 0, 0, -15, 0),   # 左转
        (0, 0, 0, 0, 15, 0),    # 右转
        
        # 7. 滚转角度变化
        (0, 0, 0, 0, 0, -20),   # 左滚
        (0, 0, 0, 0, 0, 20),    # 右滚
        
        # 8. 组合变化 - 近距离 + 角度
        (-40, 0, -60, -10, 0, 0),
        (40, 0, -60, 10, 0, 0),
        (0, -30, -60, 0, -10, 0),
        (0, 30, -60, 0, 10, 0),
        
        # 9. 组合变化 - 远距离 + 角度
        (-40, 0, 60, -10, 0, 0),
        (40, 0, 60, 10, 0, 0),
        (0, -30, 60, 0, -10, 0),
        (0, 30, 60, 0, 10, 0),
        
        # 10. 更多组合 - 覆盖对角方向
        (-40, -30, 0, 0, 0, -15),
        (40, -30, 0, 0, 0, 15),
        (-40, 30, 0, 0, 0, 15),
        (40, 30, 0, 0, 0, -15),
    ]
    
    for i, (dx, dy, dz, drx, dry, drz) in enumerate(pose_configs):
        pose = {
            'index': i + 1,
            'x': x0 + dx,
            'y': y0 + dy,
            'z': z0 + dz,
            'rx': rx0 + drx,
            'ry': ry0 + dry,
            'rz': rz0 + drz,
            'description': _get_pose_description(dx, dy, dz, drx, dry, drz)
        }
        poses.append(pose)
    
    return poses


def _get_pose_description(dx, dy, dz, drx, dry, drz):
    """生成位姿描述"""
    parts = []
    if dz < 0:
        parts.append("近")
    elif dz > 0:
        parts.append("远")
    if dx < 0:
        parts.append("左")
    elif dx > 0:
        parts.append("右")
    if dy < 0:
        parts.append("上")
    elif dy > 0:
        parts.append("下")
    if drx != 0:
        parts.append(f"俯仰{drx:+.0f}°")
    if dry != 0:
        parts.append(f"偏转{dry:+.0f}°")
    if drz != 0:
        parts.append(f"滚转{drz:+.0f}°")
    
    if not parts:
        return "基准位置"
    return " ".join(parts)


def run_auto_calibration():
    """运行自动标定移动"""
    
    print("\n" + "=" * 60)
    print("      手眼标定自动移动控制程序")
    print("=" * 60)
    print("\n【使用说明】")
    print("  1. 先手动将机械臂移动到能清晰看到标定板的位置")
    print("  2. 该位置将作为'基准位置'")
    print("  3. 程序会自动生成多个标定位姿并依次移动")
    print("  4. 每个位姿需要配合 hand_eye_calibration.py 采集数据")
    print("\n【警告】")
    print("  - 确保机械臂周围无障碍物")
    print("  - 确保急停按钮可用")
    print("  - 移动范围约为基准位置 ±80mm / ±20°")
    print("-" * 60)
    
    input("\n请先手动将机械臂移动到基准位置，然后按 Enter 继续...")
    
    # 连接机械臂
    arm = ArmController(ARM_IP, ARM_PORT)
    if not arm.connect():
        return
    
    try:
        # 登录
        arm.login()
        
        # 设置速度
        speed = input(f"\n请输入移动速度百分比 (建议10-30，直接回车使用{MOVE_SPEED}%): ").strip()
        if speed:
            arm.set_speed(int(speed))
        else:
            arm.set_speed(MOVE_SPEED)
        
        # 获取基准位姿
        print("\n正在获取基准位姿...")
        base_pose = arm.get_current_pose()
        if base_pose is None:
            print("[错误] 无法获取当前位姿")
            return
        
        print(f"\n基准位姿:")
        print(f"  位置: X={base_pose[0]:.2f}, Y={base_pose[1]:.2f}, Z={base_pose[2]:.2f} mm")
        print(f"  姿态: Rx={base_pose[3]:.2f}°, Ry={base_pose[4]:.2f}°, Rz={base_pose[5]:.2f}°")
        
        confirm = input("\n确认使用此位姿作为基准? (y/n): ").strip().lower()
        if confirm != 'y':
            print("已取消")
            return
        
        # 生成标定位姿
        poses = generate_calibration_poses(base_pose)
        print(f"\n已生成 {len(poses)} 个标定位姿")
        
        # 保存位姿列表
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        poses_file = f"calibration_poses_{timestamp}.json"
        with open(poses_file, 'w', encoding='utf-8') as f:
            json.dump({
                'base_pose': list(base_pose),
                'poses': poses,
                'timestamp': timestamp
            }, f, indent=2, ensure_ascii=False)
        print(f"位姿列表已保存至: {poses_file}")
        
        # 选择运行模式
        print("\n运行模式:")
        print("  1. 自动模式 - 依次移动到所有位姿，每个位姿暂停等待确认")
        print("  2. 手动模式 - 手动选择移动到指定位姿")
        print("  3. 预览模式 - 只显示所有位姿，不实际移动")
        
        mode = input("\n请选择模式 (1/2/3): ").strip()
        
        if mode == '1':
            # 自动模式
            run_auto_mode(arm, poses, base_pose)
        elif mode == '2':
            # 手动模式
            run_manual_mode(arm, poses, base_pose)
        elif mode == '3':
            # 预览模式
            print("\n所有标定位姿预览:")
            print("-" * 60)
            for pose in poses:
                print(f"  {pose['index']:2d}. {pose['description']}")
                print(f"      位置: [{pose['x']:.1f}, {pose['y']:.1f}, {pose['z']:.1f}] mm")
                print(f"      姿态: [{pose['rx']:.1f}, {pose['ry']:.1f}, {pose['rz']:.1f}]°")
        else:
            print("无效选择")
        
    except KeyboardInterrupt:
        print("\n\n操作中断，发送停止命令...")
        arm.stop()
    except Exception as e:
        print(f"\n运行出错: {e}")
        arm.stop()
    finally:
        arm.disconnect()


def run_auto_mode(arm, poses, base_pose):
    """自动模式：依次移动到所有位姿"""
    print("\n" + "=" * 60)
    print("          自动模式")
    print("=" * 60)
    print("\n操作说明:")
    print("  - 机械臂将依次移动到每个标定位姿")
    print("  - 每个位姿停止后，请在 hand_eye_calibration.py 中采集数据")
    print("  - 采集完成后按 Enter 继续下一个位姿")
    print("  - 输入 'q' 退出，'s' 跳过当前位姿，'r' 回到基准位置")
    print("-" * 60)
    
    collected = []
    
    for pose in poses:
        print(f"\n>>> 位姿 {pose['index']}/{len(poses)}: {pose['description']}")
        
        # 移动到目标位姿
        arm.move_to_pose(
            pose['x'], pose['y'], pose['z'],
            pose['rx'], pose['ry'], pose['rz']
        )
        
        # 获取实际位姿
        actual_pose = arm.get_current_pose()
        if actual_pose:
            print(f"    实际位姿: [{actual_pose[0]:.1f}, {actual_pose[1]:.1f}, {actual_pose[2]:.1f}, "
                  f"{actual_pose[3]:.1f}, {actual_pose[4]:.1f}, {actual_pose[5]:.1f}]")
            pose['actual_pose'] = list(actual_pose)
        
        # 等待用户确认
        print("\n    请在 hand_eye_calibration.py 中按 [S] 采集此位姿的数据")
        user_input = input("    完成后按 Enter 继续 (q=退出, s=跳过, r=回基准): ").strip().lower()
        
        if user_input == 'q':
            print("\n提前退出")
            break
        elif user_input == 's':
            print("    已跳过此位姿")
            continue
        elif user_input == 'r':
            print("    返回基准位置...")
            arm.move_to_pose(*base_pose)
            input("    按 Enter 继续...")
            # 重新移动到当前位姿
            arm.move_to_pose(
                pose['x'], pose['y'], pose['z'],
                pose['rx'], pose['ry'], pose['rz']
            )
            input("    数据采集完成后按 Enter 继续: ")
        
        collected.append(pose['index'])
        print(f"    已采集 {len(collected)}/{len(poses)} 个位姿")
    
    # 返回基准位置
    print("\n返回基准位置...")
    arm.move_to_pose(*base_pose)
    
    print("\n" + "=" * 60)
    print(f"采集完成! 共采集 {len(collected)} 个位姿")
    print("=" * 60)


def run_manual_mode(arm, poses, base_pose):
    """手动模式：手动选择位姿"""
    print("\n" + "=" * 60)
    print("          手动模式")
    print("=" * 60)
    
    while True:
        print("\n可用命令:")
        print("  [数字]  - 移动到指定位姿编号")
        print("  [list]  - 显示所有位姿")
        print("  [home]  - 返回基准位置")
        print("  [pose]  - 显示当前位姿")
        print("  [quit]  - 退出")
        
        cmd = input("\n>>> ").strip().lower()
        
        if cmd == 'quit' or cmd == 'q':
            break
        elif cmd == 'list' or cmd == 'l':
            print("\n所有标定位姿:")
            for pose in poses:
                print(f"  {pose['index']:2d}. {pose['description']}")
        elif cmd == 'home' or cmd == 'h':
            print("返回基准位置...")
            arm.move_to_pose(*base_pose)
        elif cmd == 'pose' or cmd == 'p':
            current = arm.get_current_pose()
            if current:
                print(f"当前位姿: [{current[0]:.1f}, {current[1]:.1f}, {current[2]:.1f}, "
                      f"{current[3]:.1f}, {current[4]:.1f}, {current[5]:.1f}]")
        elif cmd.isdigit():
            idx = int(cmd)
            if 1 <= idx <= len(poses):
                pose = poses[idx - 1]
                print(f"移动到位姿 {idx}: {pose['description']}")
                arm.move_to_pose(
                    pose['x'], pose['y'], pose['z'],
                    pose['rx'], pose['ry'], pose['rz']
                )
            else:
                print(f"无效编号，有效范围: 1-{len(poses)}")
        else:
            print("无效命令")
    
    # 返回基准位置
    print("\n返回基准位置...")
    arm.move_to_pose(*base_pose)


if __name__ == "__main__":
    run_auto_calibration()
