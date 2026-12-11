# 场景5: 车辆加塞：通过油门、刹车和转向跟踪平滑换道路径
import math
import carla
from config.carla_config import FIXED_DELTA_SECONDS
from scenarios.base_scenario import BaseScenario


class CutInScenario(BaseScenario):
    def __init__(self):
        super().__init__()
        self.name = "cut_in"
        self.category = "vehicle_adversarial"
        self.weather = carla.WeatherParameters(
            cloudiness=5.0, precipitation=0.0, precipitation_deposits=0.0,
            wind_intensity=0.0, fog_density=0.0, fog_distance=0.0,
            wetness=0.0, sun_azimuth_angle=90.0, sun_altitude_angle=45.0)
        self.ego_speed_ms = 50.0 / 3.6
        self.adv_speed_ms = 55.0 / 3.6
        self._cut_trigger_step = int(round(4.0 / FIXED_DELTA_SECONDS))      # RL: 4s 后切入
        self._cut_duration_steps = int(round(1.5 / FIXED_DELTA_SECONDS))     # 名义换道距离 = 初始目标速度 × 1.5s；实际完成由位置判断
        self._cut_triggered = False
        self._cut_start_step = 0
        self._adv_start_y = None
        self._cut_completed = False
        self._steer_command = 0.0
        self._speed_integral = 0.0

    def get_env_config(self):
        cfg = super().get_env_config()
        cfg["action_space"] = 2
        return cfg

    def _spawn_actors(self):
        self._spawn_ego()
        self._spawn_adv_side()
        self.world.tick()

    def _spawn_scenario_actors_impl(self):
        self._cut_triggered = False
        self._cut_start_step = 0
        self._adv_start_y = None
        self._cut_completed = False
        self._steer_command = 0.0
        self._speed_integral = 0.0
        self._spawn_adv_side()

    def _lateral(self, loc):
        return ((loc.x-self._lane_origin.x)*self._lane_right.x
                +(loc.y-self._lane_origin.y)*self._lane_right.y)

    def _spawn_adv_side(self):
        self.world.tick()
        ego_tf = self.ego_vehicle.get_transform()
        ego_loc = ego_tf.location
        fwd = ego_tf.get_forward_vector()
        right = ego_tf.get_right_vector()
        self._lane_origin = ego_loc
        self._lane_right = right
        self._lane_forward = fwd
        self._lane_yaw = ego_tf.rotation.yaw

        bp_lib = self.world.get_blueprint_library()
        adv_bp = bp_lib.find("vehicle.audi.a2") or bp_lib.filter("vehicle.*")[1]

        # 旁车在右侧车道，自车后方 15m
        adv_loc = carla.Location(
            x=ego_loc.x - fwd.x * 15 + right.x * 3.5,
            y=ego_loc.y - fwd.y * 15 + right.y * 3.5,
            z=ego_loc.z + 0.5)
        adv_sp = carla.Transform(adv_loc, ego_tf.rotation)
        self.adv_vehicle = self.world.try_spawn_actor(adv_bp, adv_sp)
        if self.adv_vehicle is None:
            raise RuntimeError("加塞车辆生成失败")

        # 先纯直行
        self.adv_vehicle.set_target_velocity(carla.Vector3D(
            float(fwd.x * self.adv_speed_ms),
            float(fwd.y * self.adv_speed_ms), 0.0))

        self._adv_start_y = self._lateral(adv_loc)     # 记录右侧车道 y 坐标
        self._ego_lane_y = 0.0       # 记录自车车道 y 坐标

    def _forward(self, loc):
        return ((loc.x-self._lane_origin.x)*self._lane_forward.x
                +(loc.y-self._lane_origin.y)*self._lane_forward.y)

    def _path_lateral(self, forward):
        if not self._cut_triggered:
            return self._adv_start_y
        t = max(0.0, min(1.0, (forward-self._cut_start_forward)/self._cut_length))
        # Smooth reference path; this never changes the actor's position directly.
        blend = 10*t**3 - 15*t**4 + 6*t**5
        return self._adv_start_y + (self._ego_lane_y-self._adv_start_y)*blend

    def step_callback(self, step_count):
        if self.adv_vehicle is None or not self.adv_vehicle.is_alive:
            return
        vehicle = self.adv_vehicle
        tf = vehicle.get_transform()
        loc = tf.location
        v = vehicle.get_velocity()
        speed = math.hypot(v.x, v.y)
        forward = self._forward(loc)
        if step_count >= self._cut_trigger_step and not self._cut_triggered:
            self._cut_triggered = True
            self._cut_start_step = step_count
            self._cut_start_forward = forward
            self._adv_start_y = self._lateral(loc)
            # Aim at the original ego lane, not a potentially deviated ego position.
            self._ego_lane_y = 0.0
            self._cut_length = max(12.0, self.adv_speed_ms *
                                   self._cut_duration_steps * FIXED_DELTA_SECONDS)

        # Pure pursuit of a point ahead on the reference path.
        lookahead = max(4.0, min(9.0, 0.4*speed))
        target_forward = forward + lookahead
        target_lateral = self._path_lateral(target_forward)
        tx = (self._lane_origin.x + self._lane_forward.x*target_forward
              + self._lane_right.x*target_lateral)
        ty = (self._lane_origin.y + self._lane_forward.y*target_forward
              + self._lane_right.y*target_lateral)
        vf, vr = tf.get_forward_vector(), tf.get_right_vector()
        dx, dy = tx-loc.x, ty-loc.y
        ahead = dx*vf.x + dy*vf.y
        sideways = dx*vr.x + dy*vr.y
        # Audi A2 controller calibration: effective wheelbase 2.5 m,
        # steering normalization 35 degrees. Tune only with trajectory checks.
        wheel_angle = math.atan2(2.0*2.5*sideways, max(1.0,ahead*ahead+sideways*sideways))
        desired = max(-0.6, min(0.6, wheel_angle/math.radians(35.0)))
        limit = 1.5 * FIXED_DELTA_SECONDS
        self._steer_command += max(-limit, min(limit, desired-self._steer_command))
        error = self.adv_speed_ms-speed
        self._speed_integral = max(-2.0, min(3.0, self._speed_integral + error*FIXED_DELTA_SECONDS))
        throttle = max(0.0, min(1.0, 0.25+0.5*error+0.15*self._speed_integral))
        brake = 0.0
        if error < -0.5:
            throttle = 0.0
            brake = min(0.4, -0.2*error)
        vehicle.apply_control(carla.VehicleControl(
            throttle=throttle, brake=brake, steer=self._steer_command))
        heading = abs((tf.rotation.yaw-self._lane_yaw+180.0)%360.0-180.0)
        if (self._cut_triggered and forward >= self._cut_start_forward+self._cut_length
                and abs(self._lateral(loc)-self._ego_lane_y)<0.25 and heading<3.0):
            self._cut_completed = True

    def _control_loop(self):
        # Use exactly the same adversary controller as training/evaluation.
        for tick in range(int(60 / FIXED_DELTA_SECONDS)):
            if not self._running or self._route_finished():
                break
            self.ego_vehicle.apply_control(carla.VehicleControl(
                throttle=0.0 if self._cut_completed else 0.4,
                brake=0.8 if self._cut_completed else 0.0, steer=0.0))
            self.world.tick()
            self.step_callback(tick+1)
            if tick % 5 == 0:
                self._record_frame(tick)
            if self.collision_sensor and self.collision_sensor.collided:
                break
