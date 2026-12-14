"""CPU-only benchmark-contract tests. No Falcor import or rendering."""
import copy
import unittest
from unittest.mock import patch

import gris_32_tree_epi_uniform_equal_time as bench


class EqualTimeDesignTests(unittest.TestCase):
    def test_pt_search_handles_fixed_overhead(self):
        # Ratio 250/34 suggests 7 SPP, but fixed frame overhead means 55 fit.
        probes = []
        def measure(spp):
            probes.append(spp)
            return dict(robustMedianMs=30 + 4 * spp)
        match = bench.select_pt_spp(250, measure)
        self.assertEqual(match["ptSpp"], 55)
        self.assertEqual(match["nextSpp"], 56)
        self.assertIn(55, probes)
        self.assertIn(56, probes)

    def test_no_fit_or_unbounded_match_is_rejected(self):
        with self.assertRaises(RuntimeError):
            bench.select_pt_spp(10, lambda spp: dict(robustMedianMs=11 * spp))
        with self.assertRaises(RuntimeError):
            bench.select_pt_spp(1000, lambda spp: dict(robustMedianMs=spp))

    def test_arm_configuration_does_not_leak_reuse_or_mutate_baseline(self):
        base = dict(scene="cornell", options=dict(samplesPerPixel=1,
            reSTIRPathTracingOptions=dict(useTemporalResampling=True),
            lightFieldOptions=dict(epiCompatibilityAlpha=.75, neighborDiagnosticSamples=8192)))
        original = copy.deepcopy(base)
        epi = bench.configuration(base, "reuse", "timing")["options"]
        pt = bench.configuration(base, "pt", "timing", 73)["options"]
        self.assertEqual(base, original)
        self.assertEqual(epi["samplesPerPixel"], 32)
        self.assertEqual(pt["samplesPerPixel"], 73)
        self.assertFalse(pt["useReSTIRPT"])
        self.assertEqual(pt["lightFieldOptions"]["neighbors"], "None")
        for options in (epi, pt):
            self.assertFalse(options["reSTIRPathTracingOptions"]["useTemporalResampling"])
            self.assertEqual(options["lightFieldOptions"]["epiCompatibilityAlpha"], 0)
            self.assertEqual(options["lightFieldOptions"]["neighborDiagnosticSamples"], 0)

    def test_static_commands_cannot_launch_renderer(self):
        prepared = dict(storage=dict(sufficient=True), outputRoot="unused", referenceSHA256="test")
        with patch.object(bench, "prerequisites", return_value={}), \
             patch.object(bench, "plan", return_value=prepared), \
             patch.object(bench, "campaign", side_effect=AssertionError("render forbidden")), \
             patch.object(bench.subprocess, "run", side_effect=AssertionError("process forbidden")):
            self.assertEqual(bench.main(["check"]), 0)
            self.assertEqual(bench.main(["plan"]), 0)

    def test_time_error_averages_squared_seed_errors(self):
        rows = {"reuse": [dict(seed=i, **{k: value for k in bench.METRICS})
                          for i, value in enumerate([1., 3.] * 4)],
                "pt": [dict(seed=i, **{k: 2. for k in bench.METRICS}) for i in range(8)]}
        timing = {name: dict(robustMedianMs=t) for name, t in (("reuse", 10), ("pt", 9))}
        inputs = dict(reference="unused", manifest=dict(referenceNoiseEstimate={}, protocol={}))
        with patch.object(bench, "sha", return_value="test"):
            result = bench.summarize_results(rows, timing, dict(ptSpp=4, nextSpp=5), inputs)
        self.assertEqual(result["rows"]["reuse"]["timeMeanSquaredError"]["rmse_subpixel"], 50)
        self.assertEqual(result["unusedMs"], 1)
        self.assertEqual(result["utilizationPercent"], 90)
        self.assertEqual(result["paired"]["rmse_subpixel"]["reuseMinusPtMean"], 0)

    def test_non_serialized_defaults_are_not_misreported_as_effective_options(self):
        base = dict(scene="cornell", options=dict(lightFieldOptions={},
            reSTIRPathTracingOptions=dict(retraceScheduleType="Compact", useReservoirCompression=False)))
        options = bench.configuration(base, "reuse", "smoke")["options"]["reSTIRPathTracingOptions"]
        self.assertNotIn("retraceScheduleType", options)
        self.assertNotIn("useReservoirCompression", options)
        base["options"]["reSTIRPathTracingOptions"]["useReservoirCompression"] = True
        with self.assertRaises(ValueError):
            bench.configuration(base, "reuse", "smoke")

    def test_one_tree_configuration_keeps_three_rounds_and_separate_pt_spp(self):
        base = dict(initialTrees=1, scene="cornell", options=dict(
            lightFieldOptions={}, reSTIRPathTracingOptions={}))
        epi = bench.configuration(base, "reuse", "quality")["options"]
        pt = bench.configuration(base, "pt", "quality", 24)["options"]
        self.assertEqual(epi["samplesPerPixel"], 1)
        self.assertEqual(epi["lightFieldOptions"]["rounds"], 3)
        self.assertEqual(epi["lightFieldOptions"]["epiNeighbors"], 6)
        self.assertEqual(pt["samplesPerPixel"], 24)
        self.assertFalse(pt["useReSTIRPT"])
        base["initialTrees"] = 16
        with self.assertRaises(ValueError):
            bench.configuration(base, "reuse", "quality")

    def test_gaussian_32_tree_arm_and_pt_isolation(self):
        base = dict(initialTrees=32, epiScoreMode="Gaussian", epiSigmaX=4., epiSigmaY=4.,
            scene="cornell", options=dict(lightFieldOptions={}, reSTIRPathTracingOptions={}))
        original = copy.deepcopy(base)
        epi = bench.configuration(base, "reuse", "quality")["options"]
        pt = bench.configuration(base, "pt", "quality", 71)["options"]
        self.assertEqual(base, original)
        self.assertEqual(epi["samplesPerPixel"], 32)
        for k, v in dict(epiScoreMode="Gaussian", epiSigmaX=4., epiSigmaY=4.,
                         rounds=3, epiNeighbors=6, epiDistanceCutoff=0., epiCompatibilityAlpha=0.).items():
            self.assertEqual(epi["lightFieldOptions"][k], v)
        self.assertTrue(bench.interleaved_calibration_required(base))
        self.assertFalse(pt["useReSTIRPT"])
        self.assertEqual(pt["samplesPerPixel"], 71)
        self.assertEqual(pt["lightFieldOptions"]["neighbors"], "None")
        self.assertEqual(bench.selection_settings({}),
                         dict(epiScoreMode="Uniform", epiSigmaX=1., epiSigmaY=1.))

    def test_invalid_weight_parameters_rejected(self):
        for value in (0., -1., float("nan"), float("inf")):
            for axis in ("epiSigmaX", "epiSigmaY"):
                with self.assertRaises(ValueError):
                    bench.selection_settings({axis: value})
        with self.assertRaises(ValueError):
            bench.selection_settings(dict(epiScoreMode="unknown"))


if __name__ == "__main__":
    unittest.main()
