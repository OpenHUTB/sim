# -*- coding: utf-8 -*-
"""仿真环境自检：确认能连上 CARLA 0.9.11，并检查本课题需要的传感器与地图是否可用。

用法：
    python mono/code/check_env.py
"""
import argparse
import sys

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

REQUIRED_BLUEPRINTS = [
    'sensor.camera.rgb',
    'sensor.camera.depth',
    'sensor.camera.semantic_segmentation',
]

# CARLA 0.9.11 自带预设里没有夜间场景，夜间需要用 sun_altitude_angle 为负值手工构造
WEATHER_PRESETS = [
    ('晴天', 'ClearNoon', None),
    ('雨天', 'HardRainNoon', None),
    ('夜间', 'Night（手工构造）', carla.WeatherParameters(
        cloudiness=10.0, precipitation=0.0, sun_altitude_angle=-90.0)),
]


def main():
    parser = argparse.ArgumentParser(description='CARLA 仿真环境自检')
    parser.add_argument('--host', default='127.0.0.1', help='仿真服务端地址')
    parser.add_argument('--port', type=int, default=2000, help='仿真服务端端口')
    parser.add_argument('--timeout', type=float, default=30.0, help='连接超时（秒）')
    args = parser.parse_args()

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(args.timeout)
        world = client.get_world()
    except Exception as exc:
        print('[失败] 连不上仿真服务端 %s:%d' % (args.host, args.port))
        print('       请先双击桌面的 启动CARLA仿真.bat，等场景窗口出现后重试。')
        print('       原始错误: %r' % (exc,))
        return 1

    print('[通过] 客户端版本 = %s' % client.get_client_version())
    print('[通过] 服务端版本 = %s' % client.get_server_version())
    print('[信息] 当前地图   = %s' % world.get_map().name)
    print('[信息] 场景 actor = %d 个' % len(world.get_actors()))

    library = world.get_blueprint_library()
    missing = []
    for blueprint_id in REQUIRED_BLUEPRINTS:
        try:
            library.find(blueprint_id)
            print('[通过] 传感器蓝图 = %s' % blueprint_id)
        except Exception:
            missing.append(blueprint_id)
            print('[缺失] 传感器蓝图 = %s' % blueprint_id)
    print('[信息] 车辆蓝图   = %d 个' % len(library.filter('vehicle.*')))

    for label, name, preset in WEATHER_PRESETS:
        if preset is None:
            preset = getattr(carla.WeatherParameters, name, None)
        if preset is None:
            print('[缺失] 天气预设 = %s（%s）' % (name, label))
            missing.append(name)
        else:
            print('[通过] 天气预设 = %s（%s，cloudiness=%.0f, precipitation=%.0f, sun_altitude=%.0f）'
                  % (name, label, preset.cloudiness, preset.precipitation, preset.sun_altitude_angle))

    if missing:
        print('\n[结论] 环境不完整，缺少: %s' % ', '.join(missing))
        return 1

    print('\n[结论] 环境自检通过，可以开始采集数据。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
