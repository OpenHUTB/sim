import carla

ROAD_ID = 7
LANE_ID = -1
START_S = 16.0
ROUTE_LENGTH = 76.0
END_MARGIN = 3.0


def route(carla_map):
    if not carla_map.name.endswith("Town10HD"):
        raise RuntimeError("共用直路场景要求使用 Town10HD 地图")
    start = carla_map.get_waypoint_xodr(ROAD_ID, LANE_ID, START_S)
    if start is None or start.is_junction:
        raise RuntimeError("配置的直路起点不可用")
    result = [start]
    for d in range(2, int(ROUTE_LENGTH) + 1, 2):
        points = start.next(float(d))
        if len(points) != 1 or points[0].is_junction:
            raise RuntimeError("共用路线经过了交叉路口")
        yaw = points[0].transform.rotation.yaw - start.transform.rotation.yaw
        if abs((yaw + 180) % 360 - 180) > 3.0:
            raise RuntimeError("共用路线的转弯幅度超过允许范围")
        result.append(points[0])
    return result


def spawn_transform(carla_map):
    tf = route(carla_map)[0].transform
    tf.location.z += 0.6
    return tf


def reached_end(location, end_transform):
    f = end_transform.get_forward_vector()
    return (
        (end_transform.location.x - location.x) * f.x
        + (end_transform.location.y - location.y) * f.y
    ) <= END_MARGIN
