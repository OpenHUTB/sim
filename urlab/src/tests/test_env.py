"""环境自检测试：确认 env_check 的各检查函数在本机可通过。"""
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import env_check  # noqa: E402


class TestEnvCheck(unittest.TestCase):
    def test_python_version_ok(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertTrue(env_check.check_python())

    def test_deps_ok(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertTrue(env_check.check_deps())
        out = buf.getvalue()
        self.assertIn("mujoco:", out)
        self.assertIn("pyzmq :", out)

    def test_mujoco_smoke_ok(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertTrue(env_check.check_mujoco_smoke())
        self.assertIn("ncon=", buf.getvalue())

    def test_config_keys_covered(self):
        """OPTIONAL_PATHS 的键与文档约定一致（防止 config.ini 键名漂移）。"""
        keys = [k for k, _ in env_check.OPTIONAL_PATHS]
        self.assertEqual(keys, ["ue_project", "bridge", "robojudo", "menagerie", "wtw"])


if __name__ == "__main__":
    unittest.main()
