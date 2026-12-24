import argparse
import csv
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default=r"E:\sim-master\sim-master\critical")
    parser.add_argument(
        "--algo", choices=["dqn", "attention_dqn", "ppo", "smooth_ppo"], default="ppo"
    )
    parser.add_argument("--scenario", default="cut_in")
    parser.add_argument(
        "--model",
        help="Absolute checkpoint path; defaults to the scenario best checkpoint",
    )
    parser.add_argument("--view", choices=["follow", "top"], default="follow")
    parser.add_argument(
        "--output", default=str(Path(__file__).parent / "model_visualization_runs")
    )
    args = parser.parse_args()
    root = Path(args.project).resolve()
    prefix = "attn_dqn" if args.algo == "attention_dqn" else args.algo
    model = (
        Path(args.model)
        if args.model
        else root / "models" / args.algo / ("%s_%s_best.pth" % (prefix, args.scenario))
    )
    if not model.is_file():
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
    print("Map: %s (must match the training map)" % world.get_map().name)
    print("Checkpoint: %s" % model)
    print("Watch the CARLA simulator window. Ctrl+C stops the run.")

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
        agent = create_agent(
            args.algo, state_size=env.observation_space, action_size=env.action_space
        )
        agent.load(str(model))
        for value in vars(agent).values():
            if isinstance(value, torch.nn.Module):
                value.eval()
        env.reset()
        scenario.spawn_scenario_actors(env)
        state = env._get_state()
        camera()
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        path = output / (
            "%s_%s_%s.csv" % (args.algo, args.scenario, time.strftime("%Y%m%d_%H%M%S"))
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
                ]
            )
            while True:
                wall_start = time.perf_counter()
                with torch.no_grad():
                    prediction = agent.act(state, evaluate=True)
                action = prediction if "dqn" in args.algo else prediction[0]
                state, reward, done, info = env.step(action)
                scenario.step_callback(env._step_count)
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
                        int(action),
                        control.throttle,
                        control.brake,
                        control.steer,
                        reward,
                        info.get("collided", False),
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
                if done:
                    break
                time.sleep(
                    max(0.0, FIXED_DELTA_SECONDS - (time.perf_counter() - wall_start))
                )
        print("Trajectory saved: %s" % path)
        time.sleep(2)
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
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
