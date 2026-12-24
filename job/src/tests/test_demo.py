"""
端到端冒烟测试：把任务段缩短为一段，跑完整闭环。
验证三件事：脚本能跑完、定深能收敛、产物能落盘。
输出写入临时目录，不覆盖 src 下的真实产物。
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import depth_demo as dd  # noqa: E402


class TestShortRunConverges(unittest.TestCase):
    def setUp(self):
        self._segments = dd.SEGMENTS
        self._here = dd.HERE
        self._tmp = tempfile.TemporaryDirectory()
        dd.SEGMENTS = [(-2.0, 8.0)]          # 只保留一段，8 s 足够收敛
        dd.HERE = self._tmp.name

    def tearDown(self):
        dd.SEGMENTS = self._segments
        dd.HERE = self._here
        self._tmp.cleanup()

    def test_run_returns_pass(self):
        rc = dd.run()
        self.assertEqual(rc, 0, "缩短后的单段定深应判定为 PASS")

    def test_outputs_written(self):
        dd.run()
        base = Path(self._tmp.name)
        self.assertTrue((base / "depth_log.csv").exists(), "缺少 depth_log.csv")
        self.assertTrue((base / "depth_result.png").exists(), "缺少 depth_result.png")

        lines = (base / "depth_log.csv").read_text(encoding="utf-8").strip().splitlines()
        self.assertGreater(len(lines), 100, "CSV 记录点过少，采样链路可能没走通")
        self.assertEqual(lines[0], "t,segment,setpoint,depth,error,vz,thrust")


if __name__ == "__main__":
    unittest.main()