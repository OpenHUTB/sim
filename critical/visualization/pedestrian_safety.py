"""使用仿真真实状态信息的参考驾驶员直路行人安全规则。

读取模拟器中参与者的位置和速度，不依赖场景计时器或模型内部状态。
此控制器用于实验，不能保证所有驾驶情形下的安全。
"""

import math


def crossing_interval(lateral, lateral_speed, half_width):
    """估计行人在未来占用自车行驶通道的时间区间。"""
    if abs(lateral_speed) < 0.05:
        return (0.0, float("inf")) if abs(lateral) <= half_width else None
    times = sorted(
        (
            (-half_width - lateral) / lateral_speed,
            (half_width - lateral) / lateral_speed,
        )
    )
    if times[1] < 0.0:
        return None
    return max(0.0, times[0]), times[1]


class PedestrianSafety:
    def __init__(self):
        self.held_ids = set()
        self.info = {}

    def apply(self, ego, walkers, control):
        tf = ego.get_transform()
        loc = tf.location
        forward = tf.get_forward_vector()
        right = tf.get_right_vector()
        vel = ego.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        # 假设减速度为 3 米每二次方秒，反应时间 0.7 秒，并保留 3 米间距。
        stopping_distance = speed * speed / 6.0 + 0.7 * speed + 3.0
        hazards = []
        cautions = []
        new_held = set()
        for ped in walkers:
            if not ped.is_alive:
                continue
            p = ped.get_location()
            pv = ped.get_velocity()
            if abs(p.z - loc.z) > 2.5:
                continue
            dx = p.x - loc.x
            dy = p.y - loc.y
            longitudinal = dx * forward.x + dy * forward.y
            lateral = dx * right.x + dy * right.y
            radius = max(ped.bounding_box.extent.x, ped.bounding_box.extent.y)
            if (
                longitudinal < -ego.bounding_box.extent.x - radius
                or longitudinal > 60.0
            ):
                continue
            gap = longitudinal - ego.bounding_box.extent.x - radius
            corridor = ego.bounding_box.extent.y + radius + 0.5
            vy = pv.x * right.x + pv.y * right.y
            facing = ped.get_transform().get_forward_vector()
            facing_lateral = facing.x * right.x + facing.y * right.y
            # 面向道路的静止行人可能随时开始横穿。
            # 提前减速接近，不等到测得行人速度后才反应。
            if (
                abs(vy) < 0.15
                and corridor < abs(lateral) < 7.0
                and lateral * facing_lateral < -0.5
                and 0.0 < longitudinal < 35.0
            ):
                cautions.append((gap, ped.id, lateral))
            interval = crossing_interval(lateral, vy, corridor)
            if interval is None or interval[0] > 2.5:
                continue
            held = ped.id in self.held_ids
            arrival = max(0.0, gap) / max(speed, 0.5)
            # 如果预计行人会在自车到达前较早通过，则不额外触发让行。
            if not held and abs(lateral) > corridor and arrival > interval[1] + 1.0:
                continue
            if held or gap <= stopping_distance:
                new_held.add(ped.id)
                hazards.append((gap, ped.id, lateral, interval[0]))
        self.held_ids = new_held
        self.info = {
            "active": bool(hazards),
            "ped_id": "",
            "gap": "",
            "lateral": "",
            "entry_time": "",
            "base_brake": control.brake,
            "stop_distance": stopping_distance,
        }
        if hazards:
            gap, ped_id, lateral, entry = min(hazards)
            self.info.update(ped_id=ped_id, gap=gap, lateral=lateral, entry_time=entry)
            control.throttle = 0.0
            # 保留原控制器的转向；若原制动更强，则保留更强制动。
            control.brake = max(
                control.brake, 1.0 if gap < speed * speed / 10.0 + 1.0 else 0.75
            )
            control.hand_brake = False
        elif cautions:
            gap, ped_id, lateral = min(cautions)
            target_speed = min(4.0, math.sqrt(5.0 * max(0.0, gap - 4.0)))
            self.info.update(
                active=True,
                ped_id=ped_id,
                gap=gap,
                lateral=lateral,
                entry_time="",
                reason="stationary_pedestrian_caution",
            )
            if speed > target_speed + 0.2:
                control.throttle = 0.0
                control.brake = max(control.brake, 0.4)
            else:
                control.throttle = min(control.throttle, 0.2)
            if gap <= 4.0:
                control.throttle = 0.0
                control.brake = max(control.brake, 0.75)
        return control
