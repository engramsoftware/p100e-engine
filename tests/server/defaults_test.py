"""Check local Qwen4 server defaults against the Python launcher."""
from pathlib import Path
import re
import runpy
import unittest


ROOT = Path(__file__).resolve().parents[2]


class ServerDefaults(unittest.TestCase):
    def test_local_qwen4(self):
        launcher = runpy.run_path(str(ROOT / "p100e.py"))
        source = (ROOT / "server/server_context.cpp").read_text(encoding="utf8")
        table = source.split(" kDefaults[] = {", 1)[1].split("};", 1)[0]
        pairs = re.findall(r'\{"(P100E_\w+)",\s*"([^"]*)"\}', table)
        self.assertTrue(pairs)
        self.assertEqual(len(pairs), len(dict(pairs)))
        env = launcher["QWEN4_FAST_ENV"]
        self.assertEqual(dict(pairs), env)
        for key, value in dict(CPU_PREFILL="0", LEND="0", CPU_PIPE="1",
                               MTP_ROWS="8", MTP_TAU="0.7").items():
            self.assertEqual(env["P100E_FN_" + key], value)
        self.assertNotIn("P100E_FN_ADAPT", env)


if __name__ == "__main__":
    unittest.main()
