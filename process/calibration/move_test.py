"""
GCR机械臂移动测试脚本

根据《GCR系列协作机器人使用手册》，通过2000端口发送脚本指令控制机械臂移动

【重要警告】
- 运行前请确保机械臂周围无障碍物
- 建议先使用低速度进行测试
- 确保急停按钮可用
"""

import socket
import time

# 机械臂配置
ARM_IP = "192.168.1.10"
ARM_PORT = 2000


def send_and_receive(sock, command, wait_time=0.5):
    """发送命令并接收响应"""
    print(f">>> 发送: {command}")
    sock.sendall(command.encode('utf-8'))
    time.sleep(wait_time)
    
    try:
        sock.settimeout(2.0)
        response = sock.recv(1024).decode('utf-8').strip()
        print(f"<<< 响应: {response}")
        return response
    except socket.timeout:
        print("<<< (无响应)")
        return None


def send_script(sock, script_content):
    """
    发送脚本指令
    多行脚本需要用 <start> 和 <end> 包裹
    """
    print("\n" + "=" * 50)
    print("发送脚本:")
    print("-" * 50)
    print(script_content)
    print("-" * 50)
    
    # 发送开始标识符
    sock.sendall(b'<start>')
    time.sleep(0.1)
    
    try:
        response = sock.recv(1024).decode('utf-8').strip()
        print(f"<<< {response}")
    except:
        pass
    
    # 发送脚本内容
    sock.sendall(script_content.encode('utf-8'))
    time.sleep(0.1)
    
    # 发送结束标识符
    sock.sendall(b'<end>')
    
    try:
        sock.settimeout(2.0)
        response = sock.recv(1024).decode('utf-8').strip()
        print(f"<<< {response}")
    except:
        pass
    
    print("=" * 50 + "\n")


def test_connection():
    """测试连接"""
    print(f"\n正在连接到机械臂 {ARM_IP}:{ARM_PORT}...")
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect((ARM_IP, ARM_PORT))
        print("连接成功!\n")
        return sock
    except socket.timeout:
        print("连接超时，请检查:")
        print(f"  1. 机械臂IP是否正确: {ARM_IP}")
        print(f"  2. 机械臂是否已上电")
        print(f"  3. 网络是否连通")
        return None
    except ConnectionRefusedError:
        print("连接被拒绝，请检查机械臂是否准备就绪")
        return None
    except Exception as e:
        print(f"连接失败: {e}")
        return None


def run_move_test():
    """运行移动测试"""
    
    print("\n" + "=" * 60)
    print("           GCR机械臂移动测试")
    print("=" * 60)
    print("\n【警告】测试前请确保:")
    print("  - 机械臂周围无障碍物和人员")
    print("  - 急停按钮可用")
    print("  - 已了解机械臂当前位置\n")
    
    input("按 Enter 键开始测试...")
    
    # 连接机械臂
    sock = test_connection()
    if not sock:
        return
    
    try:
        # 步骤1: 登录
        print("\n[步骤1] 登录机械臂...")
        response = send_and_receive(sock, "login", 2.0)
        if response and "Login success" in response:
            print("登录成功，机械臂已上电")
        elif response and "Already login" in response:
            print("机械臂已经登录")
        else:
            print("等待登录完成...")
            time.sleep(3)
        
        # 步骤2: 获取当前状态
        print("\n[步骤2] 获取当前状态...")
        response = send_and_receive(sock, "status")
        if response:
            values = response.split(';')
            if len(values) >= 12:
                print("\n当前位置:")
                print(f"  笛卡尔: X={values[0]}, Y={values[1]}, Z={values[2]}")
                print(f"          Rx={values[3]}, Ry={values[4]}, Rz={values[5]}")
                print(f"  关节:   J1={values[6]}, J2={values[7]}, J3={values[8]}")
                print(f"          J4={values[9]}, J5={values[10]}, J6={values[11]}")
        
        # 步骤3: 设置速度
        print("\n[步骤3] 设置运行速度...")
        speed = input("请输入速度百分比 (建议10-20，直接回车使用10%): ").strip()
        if not speed:
            speed = "10"
        response = send_and_receive(sock, f"speed({speed})")
        
        # 步骤4: 选择测试动作
        print("\n[步骤4] 选择测试动作:")
        print("  1. 运行已有程序")
        print("  2. 发送单行脚本指令")
        print("  3. 发送多行脚本")
        print("  4. 仅获取状态（不移动）")
        print("  5. 退出")
        
        choice = input("\n请选择 (1-5): ").strip()
        
        if choice == "1":
            # 运行已有程序
            program = input("请输入程序名 (如 test.spf): ").strip()
            if program:
                if not program.endswith('.spf'):
                    program += '.spf'
                print(f"\n正在运行程序 {program}...")
                response = send_and_receive(sock, f"run({program})", 1.0)
                
                if response:
                    if "Script start" in response:
                        print("程序开始执行...")
                        print("等待执行完成 (按 Ctrl+C 可发送停止命令)...")
                        try:
                            while True:
                                sock.settimeout(1.0)
                                try:
                                    msg = sock.recv(1024).decode('utf-8').strip()
                                    if msg:
                                        print(f"<<< {msg}")
                                        if "Script finish" in msg:
                                            print("程序执行完成!")
                                            break
                                except socket.timeout:
                                    pass
                        except KeyboardInterrupt:
                            print("\n发送停止命令...")
                            send_and_receive(sock, "stop")
                    elif "Program doesn't exist" in response:
                        print(f"程序 {program} 不存在")
                    elif "System not ready" in response:
                        print("系统未就绪，请先确保机械臂已登录")
        
        elif choice == "2":
            # 发送单行脚本
            print("\n示例脚本指令:")
            print("  movej([0,0,0,0,0,0], 50, 50, -1);  - 关节移动到零位")
            print("  movej([41,75,-95,18,5,47], 50, 50, -1);  - 移动到准备位置")
            print("  movel([x,y,z,rx,ry,rz], 100, 100, -1);  - 直线移动")
            print("  wait(2);  - 等待2秒")
            cmd = input("\n请输入脚本指令: ").strip()
            if cmd:
                send_script(sock, cmd)
                print("等待执行...")
                time.sleep(2)
        
        elif choice == "3":
            # 发送多行脚本
            print("\n请输入多行脚本 (输入空行结束):")
            print("示例:")
            print("  movej([10,0,0,0,0,0], 30, 30, -1);")
            print("  wait(1);")
            print("  movej([0,0,0,0,0,0], 30, 30, -1);")
            print("-" * 40)
            
            lines = []
            while True:
                line = input()
                if not line:
                    break
                lines.append(line)
            
            if lines:
                script = '\n'.join(lines)
                send_script(sock, script)
                print("等待执行...")
                try:
                    while True:
                        sock.settimeout(1.0)
                        try:
                            msg = sock.recv(1024).decode('utf-8').strip()
                            if msg:
                                print(f"<<< {msg}")
                                if "Script finish" in msg or "error" in msg.lower():
                                    break
                        except socket.timeout:
                            pass
                except KeyboardInterrupt:
                    print("\n发送停止命令...")
                    send_and_receive(sock, "stop")
        
        elif choice == "4":
            print("\n仅获取状态，不执行移动")
        
        else:
            print("\n退出测试")
        
        # 最后获取一次状态
        print("\n[最终状态]")
        send_and_receive(sock, "status")
        
    except KeyboardInterrupt:
        print("\n\n测试中断，发送停止命令...")
        try:
            send_and_receive(sock, "stop")
        except:
            pass
    except Exception as e:
        print(f"\n测试出错: {e}")
    finally:
        print("\n关闭连接...")
        sock.close()
        print("测试结束")


if __name__ == "__main__":
    run_move_test()
