"""物理层测试：模型编译、自由落体、PD 限幅、站立收敛。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402
import pd_demo  # noqa: E402


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string(pd_demo.build_xml())
        self.data = mujoco.MjData(self.model)

    def test_model_structure(self):
        """8 关节 + freejoint => nq=15, nu=8。"""
        self.assertEqual(self.model.nu, 8)
        self.assertEqual(self.model.nq, 15)
        self.assertEqual(self.model.nv, 14)   # freejoint 速度 6 维

    def test_free_fall_and_contact(self):
        """无控制自由下落：高度下降，落地后产生接触且数值有限。"""
        self.data.qpos[2] = 0.5
        mujoco.mj_forward(self.model, self.data)
        z0 = float(self.data.qpos[2])
        for _ in range(500):   # 1 s
            mujoco.mj_step(self.model, self.data)
        z1 = float(self.data.qpos[2])
        self.assertLess(z1, z0)
        self.assertTrue(np.isfinite(self.data.qpos).all())
        self.assertGreater(int(self.data.ncon), 0)


class TestPDControl(unittest.TestCase):
    def test_torque_clipping(self):
        """大偏差时力矩必须被限幅在 ±TAU_MAX。"""
        q = np.zeros(8)
        dq = np.zeros(8)
        tau = pd_demo.pd_torques(q, dq, target=np.full(8, 10.0))
        self.assertTrue(np.all(np.abs(tau) <= pd_demo.TAU_MAX + 1e-9))

    def test_pd_direction(self):
        """偏差为正 -> 力矩为正；速度为正 -> 阻尼项为负。"""
        q = np.zeros(8)
        tau_p = pd_demo.pd_torques(q, np.zeros(8), target=np.ones(8))
        self.assertTrue(np.all(tau_p > 0))
        tau_d = pd_demo.pd_torques(np.ones(8), np.ones(8), target=np.ones(8))
        self.assertTrue(np.all(tau_d < 0))

    def test_standing_settles(self):
        """PD 位保持 2 s：基座高度进入稳定带且倾角很小。"""
        records, verdict = pd_demo.run_sim(duration=2.0, push=False, verbose=False)
        self.assertGreater(len(records), 90)          # ~100 控制步
        arr = np.array(records)
        z_final = arr[-1, 1]
        self.assertGreater(z_final, 0.15)             # 没有瘫倒
        self.assertLess(arr[-1, 2], 10.0)             # 倾角 < 10°
        tail = arr[arr[:, 0] >= 1.5]
        self.assertLess(float(np.ptp(tail[:, 1])), 0.05)   # 后半段高度波动 < 5 cm
        self.assertTrue(np.isfinite(arr).all())


if __name__ == "__main__":
    unittest.main()
