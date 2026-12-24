"""使用 CARLA 观察相机跟随车辆。"""

import argparse
import csv
import sys
import time
from pathlib import Path


def remaining_straight_route(points, location, min_ahead=1.0):
    """按已验证直路的方向，移除车辆已经经过的路线点。"""
    if len(points) < 2:
        raise ValueError("直线路线至少需要两个点")
    dx = points[-1].x - points[0].x
    dy = points[-1].y - points[0].y
    length = (dx * dx + dy * dy) ** 0.5
    if length < 1e-6:
        raise ValueError("直线路线长度为零")
    ux, uy = dx / length, dy / length
    for index, point in enumerate(points):
        ahead = (point.x - location.x) * ux + (point.y - location.y) * uy
        if ahead >= min_ahead:
            remaining = points[index:]
            if len(remaining) >= 2:
                return remaining
            break
    raise ValueError("车辆前方剩余路线不足")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--original-autopilot",
        action="store_true",
        help="禁用额外行人安全规则，用于对照",
    )
    parser.add_argument("--project", default=r"E:\sim-master\sim-master\critical")
    parser.add_argument(
        "--control-mode", choices=["model", "autopilot"], default="model"
    )
    parser.add_argument(
        "--autopilot-start-rest",
        action="store_true",
        help="仅用于排查：自车从静止开始，会改变场景初始条件",
    )
    parser.add_argument("--tm-port", type=int, default=8050)
    parser.add_argument(
        "--algo", choices=["dqn", "attention_dqn", "ppo", "smooth_ppo"], default="ppo"
    )
    parser.add_argument("--scenario", default="cut_in")
    parser.add_argument(
        "--model",
        help="权重文件绝对路径；默认使用该算法和场景的 best 权重",
    )
    parser.add_argument("--view", choices=["follow", "top"], default="follow")
    parser.add_argument(
        "--output", default=str(Path(__file__).parent / "model_visualization_runs")
    )
    args = parser.parse_args(argv)
    if args.autopilot_start_rest and args.control_mode != "autopilot":
        parser.error("--autopilot-start-rest requires autopilot mode")
    root = Path(args.project).resolve()
    prefix = "attn_dqn" if args.algo == "attention_dqn" else args.algo
    model = (
        Path(args.model)
        if args.model
        else root / "models" / args.algo / ("%s_%s_best.pth" % (prefix, args.scenario))
    )
    if args.control_mode == "model" and not model.is_file():
        parser.error("Checkpoint does not exist: %s" % model)
    sys.path.insert(0, str(root))
    try:
        import carla
    except ImportError:
        parser.error(
            "CARLA Python API is missing. Run this script using the Python environment used for training."
        )
    from rl_algorithms import create_agent
    from scenarios import create_scenario
    from config.carla_config import (
        CARLA_HOST,
        CARLA_PORT,
        CARLA_TIMEOUT,
        FIXED_DELTA_SECONDS,
    )
    import torch

    client = carla.Client(CARLA_HOST, CARLA_PORT)
    client.set_timeout(CARLA_TIMEOUT)
    world = client.get_world()
    original_settings = world.get_settings()
    original_weather = world.get_weather()
    spectator = world.get_spectator()
    original_view = spectator.get_transform()
    scenario = create_scenario(args.scenario)
    env = None
    tm = None
    ped_safety = None
    print("地图：%s（应与训练地图一致）" % world.get_map().name)
    print("控制模式：%s" % args.control_mode)
    if args.control_mode == "model":
        print("权重文件：%s" % model)
    else:
        print(
            "Autopilot uses road routing; junction choices and speed may differ from the model. Not validated expert data."
        )
    print("请在 CARLA 模拟器窗口观察，按 Ctrl+C 停止运行。")

    def camera():
        transform = env.ego_vehicle.get_transform()
        loc = transform.location
        if args.view == "top":
            position = carla.Location(x=loc.x, y=loc.y, z=loc.z + 35)
            rotation = carla.Rotation(pitch=-90, yaw=transform.rotation.yaw)
        else:
            forward = transform.get_forward_vector()
            position = carla.Location(
                x=loc.x - 10 * forward.x, y=loc.y - 10 * forward.y, z=loc.z + 5
            )
            rotation = carla.Rotation(pitch=-20, yaw=transform.rotation.yaw)
        spectator.set_transform(carla.Transform(position, rotation))

    try:
        env = scenario.create_env()
        if args.autopilot_start_rest:
            env.scenario_params["ego_speed_ms"] = 0.0
            print("排查模式：自车从静止开始，其余场景设置不变")
        if args.control_mode == "model":
            agent = create_agent(
                args.algo,
                state_size=env.observation_space,
                action_size=env.action_space,
            )
            agent.load(str(model))
            for value in vars(agent).values():
                if isinstance(value, torch.nn.Module):
                    value.eval()
        env.reset()
        scenario.spawn_scenario_actors(env)
        if args.control_mode == "autopilot":
            tm = client.get_trafficmanager(args.tm_port)
            tm.set_synchronous_mode(world.get_settings().synchronous_mode)
            tm.set_random_device_seed(0)
            # Town10HD spawn 0 overlaps several junction connectors.
            # Explicitly select the verified straight connector, not nearest-lane matching.
            carla_map = world.get_map()
            loc = env.ego_vehicle.get_location()
            if hasattr(scenario, "get_driving_route"):
                route = [
                    wp.transform.location
                    for wp in scenario.get_driving_route(carla_map)
                ]
                route = remaining_straight_route(route, loc)
                env.ego_vehicle.set_autopilot(True, tm.get_port())
                tm.auto_lane_change(env.ego_vehicle, False)
                tm.set_path(env.ego_vehicle, route)
                print("正在使用场景定义的直线路线")
            elif (
                carla_map.name.endswith("Town10HD")
                and -70 < loc.x < -50
                and 22 < loc.y < 27
            ):
                route = []
                for distance in range(8, 37, 2):
                    wp = carla_map.get_waypoint_xodr(255, -1, float(distance))
                    if wp is None:
                        raise RuntimeError(
                            "Verified straight connector 255/-1 is unavailable"
                        )
                    route.append(wp.transform.location)
                end = carla_map.get_waypoint_xodr(20, -1, 5.0)
                if end is None:
                    raise RuntimeError("直线路线出口 road=20、lane=-1 不可用")
                route.append(end.transform.location)
                original_count = len(route)
                # Setup advances simulation before takeover; route points may now be behind ego.
                loc = env.ego_vehicle.get_location()
                route = remaining_straight_route(route, loc)
                print(
                    "Route trimmed: %d -> %d points; ego=(%.2f, %.2f), first=(%.2f, %.2f)"
                    % (original_count, len(route), loc.x, loc.y, route[0].x, route[0].y)
                )
                env.ego_vehicle.set_autopilot(True, tm.get_port())
                tm.auto_lane_change(env.ego_vehicle, False)
                tm.set_path(env.ego_vehicle, route)
                print("已指定直行路径：道路 255 车道 -1 → 道路 20 车道 -1")
                for point in route:
                    world.debug.draw_point(
                        carla.Location(x=point.x, y=point.y, z=point.z + 0.4),
                        size=0.15,
                        color=carla.Color(255, 0, 0),
                        life_time=30.0,
                    )
            else:
                raise RuntimeError(
                    "This straight route requires Town10HD and the original spawn area; refusing a guessed route"
                )
        if args.control_mode == "autopilot" and not args.original_autopilot:
            from visualization.tm_pedestrian_safety import (
                TrafficManagerPedestrianSafety,
            )

            ped_safety = TrafficManagerPedestrianSafety(env.ego_vehicle, tm, route)
            print(
                "TM pedestrian safety enabled: caution speed + exclusive braking takeover"
            )
        # 其他参与者生成并推进仿真后，重新读取状态。
        state = env._get_state()
        camera()
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        path = output / (
            "%s_%s_%s.csv"
            % (
                args.algo if args.control_mode == "model" else "autopilot",
                args.scenario,
                time.strftime("%Y%m%d_%H%M%S") + "_" + str(time.time_ns()),
            )
        )
        start_time = world.get_snapshot().timestamp.elapsed_seconds
        previous = env.ego_vehicle.get_location()
        total_reward = 0.0
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "timestamp",
                    "x",
                    "y",
                    "z",
                    "yaw_deg",
                    "speed_kmh",
                    "action",
                    "throttle",
                    "brake",
                    "steer",
                    "reward",
                    "collided",
                    "ped_guard",
                    "control_owner",
                    "ped_gap",
                    "requested_brake",
                ]
            )
            while True:
                wall_start = time.perf_counter()
                if args.control_mode == "model":
                    with torch.no_grad():
                        prediction = agent.act(state, evaluate=True)
                    action = prediction if "dqn" in args.algo else prediction[0]
                    state, reward, done, info = env.step(action)
                else:
                    action = None
                    if ped_safety is not None:
                        ped_safety.step(
                            world.get_actors().filter("walker.pedestrian.*")
                        )
                    state, reward, done, info = env.step(external_control=True)
                scenario.step_callback(env._step_count)
                # 场景回调可能改变参与者位置。
                state = env._get_state()
                camera()
                transform = env.ego_vehicle.get_transform()
                current = transform.location
                world.debug.draw_line(
                    carla.Location(x=previous.x, y=previous.y, z=previous.z + 0.3),
                    carla.Location(x=current.x, y=current.y, z=current.z + 0.3),
                    thickness=0.08,
                    color=carla.Color(0, 255, 80),
                    life_time=15.0,
                )
                previous = current
                control = env.ego_vehicle.get_control()
                elapsed = world.get_snapshot().timestamp.elapsed_seconds - start_time
                writer.writerow(
                    [
                        elapsed,
                        current.x,
                        current.y,
                        current.z,
                        transform.rotation.yaw,
                        info["ego_speed_kmh"],
                        int(action) if action is not None else "",
                        control.throttle,
                        control.brake,
                        control.steer,
                        reward,
                        info.get("collided", False),
                        ped_safety.info.get("active", False) if ped_safety else False,
                        ped_safety.info.get("owner", "") if ped_safety else "",
                        ped_safety.info.get("gap", "") if ped_safety else "",
                        (
                            ped_safety.info.get("requested_brake", "")
                            if ped_safety
                            else ""
                        ),
                    ]
                )
                total_reward += reward
                if env._step_count % 20 == 0 or done:
                    print(
                        "t=%.2fs speed=%.1fkm/h action=%s reward=%.2f collision=%s"
                        % (
                            elapsed,
                            info["ego_speed_kmh"],
                            action,
                            total_reward,
                            info.get("collided", False),
                        )
                    )
                if hasattr(scenario, "get_driving_route"):
                    end = scenario.get_driving_route(world.get_map())[-1].transform
                    direction = end.get_forward_vector()
                    remaining = (end.location.x - current.x) * direction.x + (
                        end.location.y - current.y
                    ) * direction.y
                    if remaining <= 3.0:
                        if tm is not None:
                            env.ego_vehicle.set_autopilot(False, tm.get_port())
                        env.ego_vehicle.apply_control(carla.VehicleControl(brake=1.0))
                        world.tick()
                        print(
                            "Scenario straight segment completed; stopping before junction."
                        )
                        break
                if done:
                    break
                time.sleep(
                    max(0.0, FIXED_DELTA_SECONDS - (time.perf_counter() - wall_start))
                )
        print("轨迹已保存：%s" % path)
        time.sleep(2)
    except KeyboardInterrupt:
        print("用户已停止运行。")
    finally:
        if tm is not None:
            try:
                if (
                    env is not None
                    and env.ego_vehicle is not None
                    and env.ego_vehicle.is_alive
                ):
                    env.ego_vehicle.set_autopilot(False, tm.get_port())
            finally:
                tm.set_synchronous_mode(False)
        owned = []
        for owner in (env, scenario):
            if owner is None:
                continue
            owned.extend(
                [
                    getattr(owner, "ego_vehicle", None),
                    getattr(owner, "adv_vehicle", None),
                ]
            )
            owned.extend(getattr(owner, "npc_vehicles", []))
            for pair in getattr(owner, "pedestrians", []):
                owned.extend(reversed(pair))
        if env is not None and env.collision_sensor is not None:
            env.collision_sensor.destroy()
        seen = set()
        for actor in owned:
            if actor is not None and actor.id not in seen:
                seen.add(actor.id)
                try:
                    actor.destroy()
                except RuntimeError:
                    pass
        world.set_weather(original_weather)
        spectator.set_transform(original_view)
        world.apply_settings(original_settings)


if __name__ == "__main__":
    main()
