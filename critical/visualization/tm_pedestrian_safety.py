"""Traffic Manager 适配器：紧急让行接管以外，由 TM 控制转向。"""

import math
import carla
from visualization.pedestrian_safety import PedestrianSafety


class TrafficManagerPedestrianSafety:
    def __init__(self, vehicle, tm, route):
        self.vehicle = vehicle
        self.tm = tm
        self.route = route
        self.filter = PedestrianSafety()
        self.manual = False
        self.caution = False
        self.info = {}
        # TM 默认目标速度设为道路限速，与可视化入口保持一致。
        self.tm.vehicle_percentage_speed_difference(vehicle, 0.0)

    def _resume(self):
        from visualization.driving_viewer import remaining_straight_route

        remaining = remaining_straight_route(self.route, self.vehicle.get_location())
        self.vehicle.set_autopilot(True, self.tm.get_port())
        self.tm.auto_lane_change(self.vehicle, False)
        self.tm.set_path(self.vehicle, remaining)
        self.tm.vehicle_percentage_speed_difference(self.vehicle, 0.0)
        self.manual = False

    def step(self, walkers):
        current = self.vehicle.get_control()
        command = carla.VehicleControl(
            throttle=current.throttle,
            brake=current.brake,
            steer=current.steer,
            hand_brake=current.hand_brake,
        )
        command = self.filter.apply(self.vehicle, walkers, command)
        self.info = dict(self.filter.info)
        active = self.info["active"]
        caution = active and self.info.get("reason") == "stationary_pedestrian_caution"
        hazard = active and not caution
        if hazard:
            if not self.manual:
                self.vehicle.set_autopilot(False, self.tm.get_port())
                self.manual = True
            self.vehicle.apply_control(command)
        else:
            if self.manual:
                self._resume()
            if caution:
                gap = self.info["gap"]
                target_ms = min(4.0, math.sqrt(5.0 * max(0.0, gap - 4.0)))
                limit = max(1.0, self.vehicle.get_speed_limit())
                percentage = max(0.0, 100.0 * (1.0 - target_ms * 3.6 / limit))
                self.tm.vehicle_percentage_speed_difference(self.vehicle, percentage)
            elif self.caution:
                self.tm.vehicle_percentage_speed_difference(self.vehicle, 0.0)
        self.caution = caution
        self.info["owner"] = (
            "safety_brake" if self.manual else ("tm_caution" if caution else "tm")
        )
        self.info["requested_brake"] = command.brake if self.manual else ""
