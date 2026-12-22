# 场景7: 鬼探头 — 货车停在相邻车道前方, 行人从货车车头冲出, 自车急刹
import carla
from scenarios.base_scenario import BaseScenario
from scenarios.walker_motion import CrossingMotion, spawn_controlled_pedestrian


class GhostPeekScenario(BaseScenario):
    def __init__(self):
        super().__init__()
        self.name = "ghost_peek"
        self.category = "pedestrian_danger"
        self.weather = carla.WeatherParameters(
            cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0,
            wind_intensity=0.0, fog_density=0.0, fog_distance=0.0,
            wetness=0.0, sun_azimuth_angle=90.0, sun_altitude_angle=45.0)
        self.ego_speed_ms = 40.0 / 3.6
        self._trigger_step = int(2.3 * 20)       # 2.3s 行人冲出（确保自车刹停在行人前）
        self._cross_time = int(2.0 * 20)          # 横穿 2s
        self._pause_time = 0  # 连续横穿，不在道路中间停顿

    def get_env_config(self):
        cfg = super().get_env_config()
        cfg["action_space"] = 2
        return cfg

    def _spawn_actors(self):
        self._spawn_ego()
        self._spawn_obstacle_and_pedestrian()
        self.world.tick()

    def _spawn_scenario_actors_impl(self):
        self._phase = "idle"
        self._phase_start = 0
        self._ped_start_y = None
        self._spawn_obstacle_and_pedestrian()

    def _spawn_obstacle_and_pedestrian(self):
        ego_tf = self.ego_vehicle.get_transform()
        ego_loc = ego_tf.location
        fwd = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        bp_lib = self.world.get_blueprint_library()

        # 货车在相邻车道，自车前方 32m
        truck_dist = 32.0
        truck_x = ego_loc.x + fwd.x * truck_dist + right.x * 3.5
        truck_y = ego_loc.y + fwd.y * truck_dist + right.y * 3.5
        truck_bp = bp_lib.filter("vehicle.carlamotors.carlacola")[0] \
            if bp_lib.filter("vehicle.carlamotors.carlacola") else bp_lib.filter("vehicle.*")[2]
        truck_sp = carla.Transform(
            carla.Location(x=truck_x, y=truck_y, z=ego_loc.z + 0.5),
            ego_tf.rotation)
        obs = self.world.try_spawn_actor(truck_bp, truck_sp)
        if obs is not None:
            obs.apply_control(carla.VehicleControl(brake=1.0))
            self.npc_vehicles.append(obs)

        # 行人生成在货车车头前方 3m（盲区死角）
        ped_x = ego_loc.x + fwd.x * (truck_dist + 3.0) + right.x * 5.0
        ped_y = ego_loc.y + fwd.y * (truck_dist + 3.0) + right.y * 5.0
        self._ped_yaw = ego_tf.rotation.yaw - 90.0

        ped_loc = carla.Location(x=ped_x, y=ped_y, z=ego_loc.z + 0.5)
        ped, ctrl = spawn_controlled_pedestrian(self.world, ped_loc, self._ped_yaw)
        self.pedestrians.append((ped, ctrl))
        self._ped = ped
        self._init_crossing(carla.Location(
            x=ego_loc.x+fwd.x*(truck_dist + 3.0), y=ego_loc.y+fwd.y*(truck_dist + 3.0), z=ped_loc.z), right, 5.0)

        self._crossing_motion = CrossingMotion(
            self._ped, self._cross_center, self._cross_right, 5.0,
            self._trigger_step, self._cross_time, self._pause_time)
        self._phase = 'idle'

    def step_callback(self, step_count):
        self._crossing_motion.step(step_count)
        self._phase = self._crossing_motion.phase

    def _control_loop(self):
        for tick in range(int(60 * 20)):
            if not self._running or self._route_finished():
                break
            ego_braked = tick >= self._trigger_step
            self.ego_vehicle.apply_control(
                carla.VehicleControl(throttle=0.0, brake=0.9, steer=0.0)
                if ego_braked else carla.VehicleControl(throttle=0.3, steer=0.0))
            self.step_callback(tick)
            self.world.tick()
            if tick % 5 == 0:
                self._record_frame(tick)
            if self.collision_sensor and self.collision_sensor.collided:
                break

    def cleanup(self):
        self._ped = None
        super().cleanup()
