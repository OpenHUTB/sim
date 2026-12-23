"""CARLA / HUTB 客户端单例（懒连接 + 线程安全）。

设计要点：
- 不在 import 时连接，避免服务启动就依赖后端存活；
- 世界对象每次现取，防止换图后拿到失效的 World 句柄；
- 环境变量 SIM_CARLA_HOST / SIM_CARLA_PORT 控制目标，便于将来指向远程 GPU 宿主。
"""
from __future__ import annotations

import os
import threading

HOST = os.getenv("SIM_CARLA_HOST", "127.0.0.1")
PORT = int(os.getenv("SIM_CARLA_PORT", "2000"))
TIMEOUT = float(os.getenv("SIM_CARLA_TIMEOUT", "10"))

_lock = threading.Lock()
_client = None


def get_client():
    """返回 CARLA 客户端单例（首次调用时连接）。"""
    global _client
    with _lock:
        if _client is None:
            import carla

            client = carla.Client(HOST, PORT)
            client.set_timeout(TIMEOUT)
            _client = client
        return _client


def get_world():
    """现取世界对象（换图后不会拿到失效句柄）。

    后端重启过时，进程内缓存的 client 握着一根废弃的 TCP 连接，
    所有 RPC 都会 "time-out while waiting for the simulator"。
    因此首次失败时丢弃缓存、重建连接并重试一次——服务不必跟着仿真一起重启。
    """
    try:
        return get_client().get_world()
    except RuntimeError:
        reset()
        return get_client().get_world()


def reset():
    """丢弃缓存的客户端（后端重启后调用）。"""
    global _client
    with _lock:
        _client = None
