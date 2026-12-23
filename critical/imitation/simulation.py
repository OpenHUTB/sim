import math, time
import numpy as np
import carla
from scenarios import create_scenario
from scenarios.road_layout import reached_end
from config.carla_config import (
    CARLA_HOST,
    CARLA_PORT,
    CARLA_TIMEOUT,
    FIXED_DELTA_SECONDS,
)


class Episode:
    def __init__(
        self, name, expert=False, seed=0, tm_port=8050, view=False, max_steps=500
    ):
        self.name = name
        self.expert = expert
        self.seed = seed
        self.port = tm_port
        self.view = view
        self.max_steps = max_steps
        self.env = None
        self.tm = None
        self.scenario = None
        self.guard = None
        self.rows = []

    def __enter__(self):
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(CARLA_TIMEOUT)
        self.world = self.client.get_world()
        self.settings = self.world.get_settings()
        self.weather = self.world.get_weather()
        self.spectator = self.world.get_spectator()
        self.camera = self.spectator.get_transform()
        try:
            self.scenario = create_scenario(self.name)
            self.env = self.scenario.create_env()
            self.client = self.env.client
            self.world = self.env.world
            self.env.reset()
            self.scenario.spawn_scenario_actors(self.env)
            self.route = self.scenario.get_driving_route(self.world.get_map())
            self.start = self.route[0].transform
            self.end = self.route[-1].transform
            if self.expert:
                from visualization.driving_viewer import remaining_straight_route
                from visualization.tm_pedestrian_safety import (
                    TrafficManagerPedestrianSafety,
                )

                self.tm = self.client.get_trafficmanager(self.port)
                self.tm.set_synchronous_mode(True)
                self.tm.set_random_device_seed(self.seed)
                points = remaining_straight_route(
                    [p.transform.location for p in self.route],
                    self.env.ego_vehicle.get_location(),
                )
                self.env.ego_vehicle.set_autopilot(True, self.port)
                self.tm.auto_lane_change(self.env.ego_vehicle, False)
                self.tm.set_path(self.env.ego_vehicle, points)
                self.guard = TrafficManagerPedestrianSafety(
                    self.env.ego_vehicle, self.tm, points
                )
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def observation(self):
        ego = self.env.ego_vehicle
        tf = ego.get_transform()
        f = tf.get_forward_vector()
        r = tf.get_right_vector()
        v = ego.get_velocity()
        origin = self.start.location
        rf = self.start.get_forward_vector()
        rr = self.start.get_right_vector()
        target, loc, _ = self.env._get_target()
        rel = [0.0, 0.0, 0.0, 0.0, 0.0]
        if target is not None:
            tv = target.get_velocity()
            dx = loc.x - tf.location.x
            dy = loc.y - tf.location.y
            rel = [
                (dx * f.x + dy * f.y) / 50.0,
                (dx * r.x + dy * r.y) / 10.0,
                ((tv.x - v.x) * f.x + (tv.y - v.y) * f.y) / 15.0,
                ((tv.x - v.x) * r.x + (tv.y - v.y) * r.y) / 5.0,
                1.0,
            ]
        error = math.radians(tf.rotation.yaw - self.start.rotation.yaw)
        remaining = (self.end.location.x - tf.location.x) * rf.x + (
            self.end.location.y - tf.location.y
        ) * rf.y
        return np.asarray(
            [
                math.hypot(v.x, v.y) / 15.0,
                ((tf.location.x - origin.x) * rr.x + (tf.location.y - origin.y) * rr.y)
                / 4.0,
                math.sin(error),
                math.cos(error),
            ]
            + rel
            + [remaining / 80.0],
            dtype=np.float32,
        )

    def step(self, action=None):
        wall = time.perf_counter()
        state = self.observation()
        before = self.world.get_snapshot()
        ego = self.env.ego_vehicle
        if self.expert:
            self.guard.step(self.world.get_actors().filter("walker.pedestrian.*"))
        else:
            action = np.asarray(action, dtype=np.float32)
            longitudinal, = action
            command = carla.VehicleControl(
                throttle=max(float(longitudinal), 0.0),
                brake=max(-float(longitudinal), 0.0),
                steer=0.0,
            )
            responses = self.client.apply_batch_sync(
                [carla.command.ApplyVehicleControl(ego.id, command)], False
            )
            if responses[0].error:
                raise RuntimeError(responses[0].error)
        _, reward, _, info = self.env.step(external_control=True)
        self.scenario.step_callback(self.env._step_count)
        after = self.world.get_snapshot()
        next_state = self.observation()
        collision = bool(info["collided"])
        success = reached_end(ego.get_location(), self.end) and not collision
        offroad = abs(float(next_state[1])) > 1.25  # 偏离参考路线超过 5 米
        terminated = collision or success or offroad
        truncated = not terminated and self.env._step_count >= self.max_steps
        self.result = {
            "collision": collision,
            "success": success and not offroad,
            "offroad": offroad,
            "timeout": truncated,
            "steps": self.env._step_count,
            "speed_kmh": info["ego_speed_kmh"],
        }
        post = ego.get_control()
        if self.expert:
            if post.throttle > 1e-6 and post.brake > 1e-6:
                raise RuntimeError("专家同时使用了油门和刹车，无法编码成单一带符号动作")
            action = np.asarray([post.throttle - post.brake], dtype=np.float32)
        self.rows.append(
            (
                state,
                action,
                next_state,
                terminated,
                truncated,
                before.frame,
                after.frame,
                [post.throttle, post.brake, post.steer],
                reward,
            )
        )
        if self.view:
            tf = ego.get_transform()
            f = tf.get_forward_vector()
            self.spectator.set_transform(
                carla.Transform(
                    carla.Location(
                        x=tf.location.x - 10 * f.x,
                        y=tf.location.y - 10 * f.y,
                        z=tf.location.z + 5,
                    ),
                    carla.Rotation(pitch=-20, yaw=tf.rotation.yaw),
                )
            )
            time.sleep(max(0.0, FIXED_DELTA_SECONDS - (time.perf_counter() - wall)))
        else:
            time.sleep(0.005)
        if self.env.collision_sensor.collided:
            self.result.update(collision=True, success=False, timeout=False)
            terminated = True
            truncated = False
            row = list(self.rows[-1])
            row[3:5] = [True, False]
            self.rows[-1] = tuple(row)
        return state, action, next_state, terminated, truncated, reward

    def __exit__(self, *args):
        try:
            if self.tm is not None:
                if self.env and self.env.ego_vehicle and self.env.ego_vehicle.is_alive:
                    self.env.ego_vehicle.set_autopilot(False, self.port)
                self.tm.set_synchronous_mode(False)
        finally:
            actors = {}
            if self.env and self.env.collision_sensor:
                self.env.collision_sensor.destroy()
            for owner in (self.env, self.scenario):
                if owner is None:
                    continue
                for actor in [
                    getattr(owner, "ego_vehicle", None),
                    getattr(owner, "adv_vehicle", None),
                ] + getattr(owner, "npc_vehicles", []):
                    if actor:
                        actors[actor.id] = actor
                for pair in getattr(owner, "pedestrians", []):
                    for actor in pair:
                        if actor:
                            actors[actor.id] = actor
            for actor in actors.values():
                try:
                    if actor.is_alive:
                        actor.destroy()
                except RuntimeError:
                    pass
            self.world.set_weather(self.weather)
            self.spectator.set_transform(self.camera)
            self.world.apply_settings(self.settings)
