# Copyright (C) 2026 Lu Verissimo. Independent performance study of AutoDock-GPU;
# not affiliated with or endorsed by Scripps Research. GPL-2.0-or-later, see LICENSE.
"""Tests for the KS criterion in scripts/dist_compare.py. Run with: python3 -m unittest discover -s tests

Every value here is made up and sockets are blocked. The expected p-values for D > 0 are the output of
ks() before the fix for D = 0 (scripts/dist_compare.py at 651b2ee). See CORRECTIONS.md, 2026-12-07.
"""
import ast, contextlib, io, math, os, runpy, sys, tempfile, unittest
from unittest import mock

TOOL = os.path.join(os.path.dirname(__file__), "..", "scripts", "dist_compare.py")
REF = [float(i) for i in range(10)]


def load_ks():
    """ks() alone: the script runs at import, so only that function is taken from its source."""
    with open(TOOL) as f:
        tree = ast.parse(f.read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ks")
    ns = {"math": math}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), TOOL, "exec"), ns)
    return ns["ks"]


def no_network(test):
    for target in ("socket.socket.connect", "socket.create_connection"):
        p = mock.patch(target, side_effect=AssertionError("network used in a test"))
        p.start()
        test.addCleanup(p.stop)


class Ks(unittest.TestCase):
    def setUp(self):
        no_network(self)
        self.ks = load_ks()

    def test_identical_samples_give_p_of_one(self):
        self.assertEqual(self.ks(REF, REF), (0, 1))

    def test_same_distribution_in_another_order_gives_p_of_one(self):
        self.assertEqual(self.ks(REF, REF[::-1]), (0, 1))

    def test_same_distribution_with_another_sample_size_gives_p_of_one(self):
        self.assertEqual(self.ks([1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]), (0, 1))

    def test_d_above_zero_is_unchanged(self):
        cases = ((REF[:9] + [100.0], 0.1, 0.9999999942894181),
                 ([x + 2 for x in REF], 0.2, 0.9747892465409951),
                 ([x + 3 for x in REF], 0.3, 0.6750781537165951))
        for variant, d, p in cases:
            with self.subTest(d=d):
                got_d, got_p = self.ks(REF, variant)
                self.assertAlmostEqual(got_d, d)
                self.assertEqual(got_p, p)

    def test_disjoint_samples_still_fail(self):
        d, p = self.ks(REF, [x + 50 for x in REF])
        self.assertEqual(d, 1)
        self.assertLess(p, 0.01)


DLG = """\
    CLUSTERING HISTOGRAM
    ____________________
 1 | {e:9.2f} |   1 | {e:9.2f} |   1 |#

    RMSD TABLE
    __________
   1      1      1     {e:9.2f}     0.00     1.00     RANKING
"""


class Cli(unittest.TestCase):
    """The whole tool on .dlg files: one complex, reference, its null and one candidate."""

    def setUp(self):
        no_network(self)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def run_tool(self, ref, variant):
        for build, values in (("ref", ref), ("ref_null", ref), ("cand", variant)):
            for seed, e in enumerate(values):
                with open(os.path.join(self.dir, f"c1_{build}_s{seed}_r1.dlg"), "w") as f:
                    f.write(DLG.format(e=e))
        argv = ["dist_compare.py", "ref", self.dir, "--boot", "200", "--boot-seed", "1", "--tol-median", "1000",
                "--tol-mean", "1000", "--ks-alpha", "0.01", "--min-interpretable", "1"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            runpy.run_path(TOOL, run_name="__main__")
        text = out.getvalue()
        row = next(l.split("\t") for l in text.splitlines() if l.startswith("c1\tcand\t") and len(l.split("\t")) == 13)
        return row, text

    def test_identical_inputs_pass(self):
        row, text = self.run_tool(REF, REF)
        self.assertEqual((row[8], row[9], row[12]), ("0.000", "1.000", "-"))
        self.assertIn("VERDICT cand: PASS", text)

    def test_disjoint_inputs_still_fail_ks(self):
        row, _ = self.run_tool(REF, [x + 50 for x in REF])
        self.assertEqual(row[8], "1.000")
        self.assertIn("KS", row[12].split(","))


if __name__ == "__main__":
    unittest.main()
