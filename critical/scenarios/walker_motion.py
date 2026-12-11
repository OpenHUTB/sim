"""训练、评估和手动演示共用的行人物理横穿控制。"""

import math
import carla
from config.carla_config import FIXED_DELTA_SECONDS


def spawn_controlled_pedestrian(world, location, yaw):
    blueprints = world.get_blueprint_library().filter("walker.pedestrian.*")
    for bp in blueprints:
        ped = world.try_spawn_actor(
            bp, carla.Transform(location, carla.Rotation(yaw=yaw))
        )
        if ped is not None:
            ped.apply_control(carla.WalkerControl(speed=0.0))
            return ped, None
    raise RuntimeError("行人生成位置被占用或无效；程序不会自动换位置生成")


class CrossingMotion:
    def __init__(
        self, ped, center, right, half_width, trigger_step, half_steps, pause_steps
    ):
        self.ped = ped
        self.center = center
        self.right = right
        self.width = half_width
        self.trigger = trigger_step
        self.pause_steps = pause_steps
        self.dt = FIXED_DELTA_SECONDS
        self.speed = half_width / (half_steps * self.dt)
        self.phase = "idle"
        self.pause_start = 0

    def stop(self):
        if self.ped is not None and self.ped.is_alive:
            self.ped.apply_control(carla.WalkerControl(speed=0.0))

    def walk_to(self, lateral):
        loc = self.ped.get_location()
        dx = self.center.x + self.right.x * lateral - loc.x
        dy = self.center.y + self.right.y * lateral - loc.y
        distance = math.hypot(dx, dy)
        if distance <= 0.08:
            self.stop()
            return True
        control = carla.WalkerControl()
        control.direction = carla.Vector3D(dx / distance, dy / distance, 0.0)
        control.speed = min(self.speed, distance / self.dt)
        control.jump = False
        self.ped.apply_control(control)
        return False

    def step(self, step):
        if self.ped is None or not self.ped.is_alive:
            self.phase = "unavailable"
            return
        if self.phase == "idle":
            if step < self.trigger:
                self.stop()
                return
            self.phase = "second_half" if self.pause_steps <= 0 else "first_half"
        if self.phase == "first_half":
            if self.walk_to(0.0):
                self.phase = "paused"
                self.pause_start = step
        elif self.phase == "paused":
            self.stop()
            if step - self.pause_start >= self.pause_steps:
                self.phase = "second_half"
                self.walk_to(-self.width)
        elif self.phase == "second_half":
            if self.walk_to(-self.width):
                self.phase = "done"
        else:
            self.stop()
