"""连续动作 GAIL 的场景选择与任务完成判定。"""

import math
from scenarios import SCENARIO_REGISTRY
PEDESTRIAN_SCENARIOS = [
    "pedestrian_cross",
    "ghost_peek",
    "jaywalking",
    "night_pedestrian",
    "fog_ghost",
]
GAIL_SCENARIOS = PEDESTRIAN_SCENARIOS + [
    name for name in SCENARIO_REGISTRY if name not in PEDESTRIAN_SCENARIOS
]


def stopped_behind(ego, lead):
    """直路停车判定：保险杠间距为正，且两车都接近静止。"""
    if lead is None or not lead.is_alive:
        return False
    tf = ego.get_transform()
    loc = lead.get_location()
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    dx, dy = loc.x - tf.location.x, loc.y - tf.location.y
    gap = dx * f.x + dy * f.y - ego.bounding_box.extent.x - lead.bounding_box.extent.x
    lateral = abs(dx * r.x + dy * r.y)
    ev, lv = ego.get_velocity(), lead.get_velocity()
    return (
        gap > 0.5
        and lateral < 1.0
        and math.hypot(ev.x, ev.y) < 0.5 / 3.6
        and math.hypot(lv.x, lv.y) < 0.5 / 3.6
    )


def create_episode(name, *args, **kwargs):
    if name not in GAIL_SCENARIOS:
        raise ValueError("GAIL 不支持该场景：" + name)
    from imitation.simulation import Episode

    if name != "emergency_brake":
        return Episode(name, *args, **kwargs)

    class EmergencyStopEpisode(Episode):
        stopped_steps = 0

        def step(self, action=None):
            row = super().step(action)
            valid = (
                not self.result["collision"]
                and not self.result["offroad"]
                and getattr(self.scenario, "_brake_done", False)
                and stopped_behind(self.env.ego_vehicle, self.env.adv_vehicle)
            )
            self.stopped_steps = self.stopped_steps + 1 if valid else 0
            from config.carla_config import FIXED_DELTA_SECONDS

            success = self.stopped_steps >= int(math.ceil(1.0 / FIXED_DELTA_SECONDS))
            # 越过停止的前车并到达路线终点，不计为该任务成功。
            self.result["success"] = success
            self.result["success_reason"] = "stopped_behind_lead" if success else None
            terminated = bool(
                self.result["collision"] or self.result["offroad"] or success
            )
            truncated = not terminated and self.env._step_count >= self.max_steps
            self.result["timeout"] = truncated
            saved = list(self.rows[-1])
            saved[3:5] = [terminated, truncated]
            self.rows[-1] = tuple(saved)
            result = list(row)
            result[3:5] = [terminated, truncated]
            return tuple(result)

    return EmergencyStopEpisode(name, *args, **kwargs)
