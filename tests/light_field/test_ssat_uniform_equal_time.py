"""CPU-only contract tests for uniform PrunedRace matched-time configuration."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch
import gris_1_tree_ssat_uniform_equal_time as bench


class UniformEqualTimeTests(unittest.TestCase):
    def base(self):
        return dict(initialTrees=1, scene="cornell", options=dict(
            reSTIRPathTracingOptions=dict(useTemporalResampling=True),
            lightFieldOptions=dict(neighborDiagnosticSamples=8192)))

    def test_uniform_arm_and_no_reuse_pt(self):
        base = self.base()
        original = copy.deepcopy(base)
        a = bench.configuration(base, "reuse", "quality")["options"]
        b = bench.configuration(base, "pt", "quality", 24)["options"]
        self.assertEqual(base, original)
        self.assertEqual(a["samplesPerPixel"], 1)
        self.assertEqual(a["lightFieldOptions"]["ssatSampler"], "PrunedRace")
        self.assertEqual(a["lightFieldOptions"]["jointPoolBuilder"], "SSAT")
        self.assertEqual(a["lightFieldOptions"]["rounds"], 3)
        self.assertEqual(a["lightFieldOptions"]["spatialNeighbors"] + a["lightFieldOptions"]["angularNeighbors"], 6)
        self.assertEqual(b["samplesPerPixel"], 24)
        self.assertFalse(b["useReSTIRPT"])
        self.assertEqual(b["lightFieldOptions"]["neighbors"], "None")
        self.assertEqual(b["lightFieldOptions"]["ssatSampler"], "Race")
        for opts in (a, b):
            self.assertFalse(opts["reSTIRPathTracingOptions"]["useTemporalResampling"])
            self.assertEqual(opts["lightFieldOptions"]["neighborDiagnosticSamples"], 0)
            self.assertFalse(opts["lightFieldOptions"]["repurposing"])

    def test_invalid_counts_and_smoke_only_transport_diagnostics(self):
        for spp in (0, 129):
            with self.assertRaises(ValueError):
                bench.configuration(self.base(), "pt", "timing", spp)
        base = self.base()
        base["initialTrees"] = 32
        with self.assertRaises(ValueError):
            bench.configuration(base, "reuse", "quality")
        for method, phase, expected in (("reuse", "smoke", True), ("pt", "smoke", False),
                                         ("reuse", "timing", False), ("reuse", "quality", False)):
            self.assertEqual(bench.configuration(self.base(), method, phase)["options"]["lightFieldOptions"]["validateTransport"], expected)

    def test_shared_interleaved_timing_uses_ssat_callbacks_and_rotates_order(self):
        calls = []
        def launch(root, label, cfg, inputs):
            calls.append((label, cfg))
            return Path(label)
        with patch.object(bench.common, "samples_from", return_value=[10.] * 16), \
             patch.object(bench.common, "write_json"):
            bench.common.interleaved_times(Path("unused"), dict(base=self.base()), 24, "test", bench.configuration, launch)
        self.assertEqual([c[0] for c in calls], [f"test/{name}-r{i}" for i, names in enumerate(
            (("reuse", "pt", "pt-next"), ("pt", "pt-next", "reuse"), ("pt-next", "reuse", "pt"))) for name in names])
        for _, cfg in calls:
            opts = cfg["options"]
            if cfg["method"] == "reuse":
                self.assertEqual(opts["lightFieldOptions"]["jointPoolBuilder"], "SSAT")
                self.assertEqual(opts["samplesPerPixel"], 1)
            else:
                self.assertIn(opts["samplesPerPixel"], (24, 25))
                self.assertFalse(opts["useReSTIRPT"])

    def test_archived_statistics_require_real_counters_without_new_schema_fields(self):
        stats = dict(targets=6435, freshPaths=6435, anchorShifts=0, temporalDomains=0,
            temporalDispatchesThisFrame=0, jointNeighborSelection="Weighted", ssatSampler="PrunedRace",
            ssatCompatibility="None", reuseCandidateSlots=6, compatibilityHitBytes=0,
            ssatQueriesPerInteriorTarget=63, reuseInverseTests=10)
        stats.update({k: 0 for k in ("identityFailures", "inverseFailures", "repeatedIdentityFailures",
                                    "reuseInverseFailures", "reuseIdentityFailures", "rejectedDeltaConnectionFailures")})
        bench.audit_statistics(stats, [65, 33], True)
        for key in ("freshPaths", "ssatQueriesPerInteriorTarget", "reuseCandidateSlots"):
            with self.assertRaises(AssertionError):
                bench.audit_statistics({**stats, key: -1}, [65, 33], True)


if __name__ == "__main__":
    unittest.main()
