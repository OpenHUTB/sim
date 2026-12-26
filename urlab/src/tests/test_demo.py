"""端到端测试：以缩短任务段跑完整闭环，校验判定逻辑与产物。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pd_demo  # noqa: E402


class TestDemoFast(unittest.TestCase):
    def test_fast_run_passes(self):
        """--fast 同参数（4 s、无扰动）应判 PASS。"""
        records, verdict = pd_demo.run_sim(duration=4.0, push=False, verbose=False)
        self.assertTrue(verdict["pass"], msg=verdict["reason"])
        self.assertIn("z_stance", verdict)
        self.assertGreater(verdict["z_stance"], 0.15)

    def test_record_schema(self):
        """每行 6 列：t, z, tilt, jerr, ncon, push。"""
        records, _ = pd_demo.run_sim(duration=1.0, push=False, verbose=False)
        self.assertEqual(len(records[0]), 6)
        self.assertAlmostEqual(records[0][0], 0.0)          # 首行 t=0
        self.assertAlmostEqual(records[-1][0], 0.98, delta=0.03)

    def test_main_fast_exit_zero(self):
        """main(['--fast']) 返回 0。"""
        self.assertEqual(pd_demo.main(["--fast"]), 0)


if __name__ == "__main__":
    unittest.main()
