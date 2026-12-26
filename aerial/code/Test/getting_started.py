"""OpenHUTB 无人机环境搭建测试：连接 AirSim，起飞、俯视拍照、降落。

用法（在 air_detect 环境中运行，需先启动 AirSimNH.exe）::

    python getting_started.py              # 默认 20 m、俯视 -90°
    python getting_started.py 40           # 40 m、俯视
    python getting_started.py 40 -45       # 40 m、斜视 45°

运行成功后会在脚本同目录生成 ``getting_started.png``。
"""

import math
import os
import sys
import time

import airsim
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "getting_started.png")

alt = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
pitch_deg = float(sys.argv[2]) if len(sys.argv) > 2 else -90.0

# 连接 OpenHUTB / AirSim 无人机仿真环境（默认 RPC 端口 41451）
client = airsim.MultirotorClient()
client.confirmConnection()
print("[1/5] connected")

# 接管控制权并解锁
client.enableApiControl(True)
client.armDisarm(True)

# 起飞并爬升到目标高度（NED 坐标系中向上为负 z）
client.takeoffAsync().join()
print("[2/5] took off")

client.moveToZAsync(-alt, 3.0).join()
time.sleep(2.0)
pos = client.getMultirotorState().kinematics_estimated.position
print(f"[3/5] hover at z={pos.z_val:.2f} (target {-alt:.1f})")

# 把机载相机转到俯视/斜视
pitch_rad = math.radians(pitch_deg)
client.simSetCameraPose(
    "0",
    airsim.Pose(airsim.Vector3r(0, 0, 0), airsim.to_quaternion(pitch_rad, 0, 0)),
)
time.sleep(1.5)

# 取一帧并保存
png = client.simGetImage("0", airsim.ImageType.Scene)
if not png:
    print("FAILED: no image from camera '0'")
    sys.exit(1)

img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
cv2.imwrite(OUT, img)
print(f"[4/5] saved: {OUT} ({img.shape[1]}x{img.shape[0]})")

# 降落
client.landAsync().join()
client.armDisarm(False)
client.enableApiControl(False)
print("[5/5] landed, done")
