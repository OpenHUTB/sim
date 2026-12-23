# -*- coding: utf-8 -*-
"""最小采集验证：同步模式下采集 RGB 与深度图像，并输出目标距离真值示例。

真值来源：仿真中目标车辆的三维包围盒与位姿，不用人工标注。
默认在自车前方 18 m 处放一辆目标车，采若干帧后打印真值与内参，供后续测距算法对齐。

用法：
    python mono/code/capture_demo.py --frames 3
输出：
    data/output/mono/capture/rgb_*.png、depth_*.png、labels_demo.csv
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

try:
    import carla
except ImportError:
    raise SystemExit(
        '[失败] 当前 Python 解释器里没有 carla 模块。\n'
        '       本模块必须在 Python 3.7 下运行（carla 0.9.11 客户端只支持 3.7）。\n'
        '       VS Code 里按 Ctrl+Shift+P -> Python: Select Interpreter，选 3.7.8 后重试；\n'
        '       或在终端直接执行：\n'
        '       "%s" %s' % ('C:\\Users\\30974\\AppData\\Local\\Programs\\Python\\Python37\\python.exe',
                          __file__))

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / 'data' / 'output' / 'mono' / 'capture'


def parse_args():
    parser = argparse.ArgumentParser(description='最小采集验证：RGB + 深度 + 距离真值')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=2000)
    parser.add_argument('--frames', type=int, default=3, help='保存的 RGB 帧数')
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--fov', type=float, default=90.0)
    parser.add_argument('--target-gap', type=float, default=18.0, help='目标车与自车的纵向间距（米）')
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT), help='输出目录')
    return parser.parse_args()


def camera_blueprint(library, blueprint_id, args):
    blueprint = library.find(blueprint_id)
    blueprint.set_attribute('image_size_x', str(args.width))
    blueprint.set_attribute('image_size_y', str(args.height))
    blueprint.set_attribute('fov', str(args.fov))
    return blueprint


def main():
    args = parse_args()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)
    try:
        world = client.get_world()
    except Exception as exc:
        print('[失败] 连不上仿真服务端，请先启动 启动CARLA仿真.bat')
        print('       原始错误: %r' % (exc,))
        return 1

    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.05
    world.apply_settings(settings)

    actors = []
    rgb_frames = []
    depth_frames = []
    try:
        library = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        ego = world.spawn_actor(library.filter('vehicle.*')[0], spawn_points[5])
        actors.append(ego)

        transform = spawn_points[5]
        target_location = carla.Location(
            x=transform.location.x + args.target_gap,
            y=transform.location.y,
            z=transform.location.z,
        )
        target = world.spawn_actor(
            library.filter('vehicle.*')[1],
            carla.Transform(target_location, transform.rotation),
        )
        actors.append(target)

        mount = carla.Transform(carla.Location(x=1.6, z=2.4))
        rgb_cam = world.spawn_actor(camera_blueprint(library, 'sensor.camera.rgb', args), mount, attach_to=ego)
        depth_cam = world.spawn_actor(camera_blueprint(library, 'sensor.camera.depth', args), mount, attach_to=ego)
        actors.extend([rgb_cam, depth_cam])

        rgb_cam.listen(lambda image: rgb_frames.append(image) if len(rgb_frames) < args.frames else None)
        depth_cam.listen(lambda image: depth_frames.append(image) if len(depth_frames) < 1 else None)

        for _ in range(60):
            world.tick()
            time.sleep(0.01)

        if not rgb_frames or not depth_frames:
            print('[失败] 没有收到图像帧，检查仿真是否卡在加载中')
            return 1

        for image in rgb_frames:
            image.save_to_disk(str(output_dir / ('rgb_%06d.png' % image.frame)))
        depth_frames[0].save_to_disk(str(output_dir / ('depth_%06d.png' % depth_frames[0].frame)))

        ego_location = ego.get_location()
        target_center = target.get_location()
        distance = math.sqrt((ego_location.x - target_center.x) ** 2 +
                             (ego_location.y - target_center.y) ** 2)
        box = target.bounding_box
        focal = args.width / (2.0 * math.tan(math.radians(args.fov) / 2.0))

        csv_path = output_dir / 'labels_demo.csv'
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['frame', 'type_id', 'center_distance_m',
                             'bbox_extent_x_m', 'bbox_extent_y_m', 'bbox_extent_z_m'])
            for image in rgb_frames:
                writer.writerow([image.frame, target.type_id, '%.3f' % distance,
                                 '%.3f' % box.extent.x, '%.3f' % box.extent.y, '%.3f' % box.extent.z])

        print('[通过] 保存 RGB 帧 %d 张 -> %s' % (len(rgb_frames), output_dir))
        print('[通过] 保存深度帧 1 张')
        print('[信息] 图像尺寸 = %dx%d, fov = %.0f, fx = fy = %.2f' % (args.width, args.height, args.fov, focal))
        print('[信息] 真值示例：类别 = %s，中心距离 = %.2f m' % (target.type_id, distance))
        print('[信息] 真值示例：3D 包围盒 extent = (%.2f, %.2f, %.2f) m' % (box.extent.x, box.extent.y, box.extent.z))
        print('[信息] 真值表 -> %s' % csv_path)
        return 0
    finally:
        for actor in actors:
            try:
                actor.destroy()
            except Exception:
                pass
        world.apply_settings(original_settings)


if __name__ == '__main__':
    sys.exit(main())
