"""
物理参数与控制律的单元测试：不启动仿真，只核对公式、符号与量纲。

运行方式：
    python tests/run_all_tests.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import depth_demo as dd  # noqa: E402


class TestGeometryAndMass(unittest.TestCase):
    def test_fin_mass(self):
        """尾鳍 0.40 x 0.04 x 0.20 m、密度 500 kg/m^3，应为 1.6 kg。"""
        fin = dd.FIN_SIZE[0] * dd.FIN_SIZE[1] * dd.FIN_SIZE[2] * dd.FIN_DENSITY
        self.assertAlmostEqual(fin, 1.6, places=6)

    def test_total_mass(self):
        """壳体 15.0 kg + 尾鳍 1.6 kg = 16.6 kg。"""
        fin = dd.FIN_SIZE[0] * dd.FIN_SIZE[1] * dd.FIN_SIZE[2] * dd.FIN_DENSITY
        self.assertAlmostEqual(dd.HULL_MASS + fin, 16.6, places=6)

    def test_xml_is_six_dof_free_body(self):
        """必须是带 freejoint 的自由体，否则定深无意义。"""
        xml = dd.rov_xml()
        self.assertIn('body name="rov"', xml)
        self.assertIn("<freejoint/>", xml)
        self.assertIn('integrator="implicitfast"', xml)
        self.assertIn('gravity="0 0 -9.81"', xml)


class TestBuoyancy(unittest.TestCase):
    def test_net_buoyancy_positive(self):
        """浮力取重力 1.02 倍，净浮力必须为正，否则 ROV 会自己沉底。"""
        mass = 16.6
        net = mass * dd.G * dd.BUOYANCY_RATIO - mass * dd.G
        self.assertGreater(net, 0.0)

    def test_net_buoyancy_value(self):
        """净浮力应等于重力的 2%，即 3.26 N。"""
        mass = 16.6
        net = mass * dd.G * dd.BUOYANCY_RATIO - mass * dd.G
        self.assertAlmostEqual(net, mass * dd.G * 0.02, places=6)
        self.assertAlmostEqual(net, 3.26, places=2)


class TestCascadeThrust(unittest.TestCase):
    def test_downward_when_target_below(self):
        """目标在下方（误差为负）时推力必须为负。"""
        u = dd.cascade_thrust(error=-1.0, vz=0.0, mass=16.6, net_buoyancy=3.26)
        self.assertLess(u, 0.0)

    def test_upward_when_target_above(self):
        """目标在上方（误差为正）时推力必须为正。"""
        u = dd.cascade_thrust(error=1.0, vz=0.0, mass=16.6, net_buoyancy=3.26)
        self.assertGreater(u, 0.0)

    def test_saturation_at_max_thrust(self):
        """极端误差下推力不超过 MAX_THRUST，防止推进器输出越界。"""
        for err in (-100.0, 100.0):
            u = dd.cascade_thrust(err, 0.0, 16.6, 3.26)
            self.assertLessEqual(abs(u), dd.MAX_THRUST + 1e-9)

    def test_hover_equals_negative_net_buoyancy(self):
        """误差为零且静止时，推力应正好抵消净浮力。"""
        u = dd.cascade_thrust(0.0, 0.0, 16.6, 3.26)
        self.assertAlmostEqual(u, -3.26, places=6)

    def test_velocity_setpoint_is_clipped(self):
        """期望垂速限幅生效：误差 10 m 时 v_des 应取 V_MAX 而不是 KP*e。"""
        u = dd.cascade_thrust(10.0, 0.0, 16.6, 3.26)
        expected = min(16.6 * dd.KV * dd.V_MAX - 3.26, dd.MAX_THRUST)
        self.assertAlmostEqual(u, expected, places=6)


if __name__ == "__main__":
    unittest.main()