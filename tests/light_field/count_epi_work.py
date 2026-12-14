"""Diagnostic-only GPU work counters for the isolated EPI cost investigation.

Statistics slots unused by this temporal-off, validation-off experiment carry
sampled operation counts. These names must not be interpreted as validation
failures; clean timing runs never use these instrumented shaders.
"""
import argparse
from pathlib import Path
from investigate_epi_cost import Investigation, replace, read, write_json


def patches(rig, epi):
    n = rig.original["LFNeighbors.slang"].decode().replace("\r\n", "\n")
    e = rig.original["LFEPISelector.slang"].decode().replace("\r\n", "\n")
    r = rig.original["LFReuse.cs.slang"].decode().replace("\r\n", "\n")
    if epi:
        e = replace(e, "static const uint kLFEPIWidth = 8;", """static const uint kLFEPIWidth = 8;
static uint costQueries = 0, costPeriods = 0, costPhases = 0;
static uint costOffers = 0, costDuplicates = 0, costWorst = 0;
uint4 epiCostA() { return uint4(costQueries, costPeriods, costPhases, costOffers); }
uint2 epiCostB() { return uint2(costDuplicates, costWorst); }
""")
        e = replace(e, "        float key = lfEPILogRace(epoch, target, group) - logScore;", "        ++costOffers;\n        float key = lfEPILogRace(epoch, target, group) - logScore;")
        e = replace(e, "for (uint i = 0; i < count; ++i) if (groups[i] == group)", "for (uint i = 0; i < count; ++i) { ++costDuplicates; if (groups[i] == group)")
        e = replace(e, "            return;\n        }\n        if (count == capacity)", "            return;\n        } }\n        if (count == capacity)")
        e = replace(e, "                if (better(keys[slot], groups[slot], keys[i], groups[i])) slot = i;", "                { ++costWorst; if (better(keys[slot], groups[slot], keys[i], groups[i])) slot = i; }")
        e = replace(e, "        // The divisor is an immutable binary32", "        ++costPhases;\n        // The divisor is an immutable binary32")
        e = replace(e, "        cameraView = 0.f;", "        ++costPeriods;\n        cameraView = 0.f;")
        e = replace(e, "        cameraViews = 0.f;", "        ++costQueries;\n        cameraViews = 0.f;")
        values = "uint4 a = epiCostA(); uint2 b = epiCostB();"
    else:
        n = replace(n, "static const uint kLFInvalid = 0xffffffffu;", """static const uint kLFInvalid = 0xffffffffu;
static uint costRanges = 0, costAddresses = 0, costPositive = 0;
static uint costFullWeights = 0, costRaceKeys = 0, costInserts = 0;
uint4 ssatCostA() { return uint4(costRanges, costAddresses, costPositive, costFullWeights); }
uint2 ssatCostB() { return uint2(costRaceKeys, costInserts); }
""")
        n = replace(n, '    SampleGenerator rng = SampleGenerator(uint2(group, target ^ 0x574e4549u), seed);', '    ++costRaceKeys;\n    SampleGenerator rng = SampleGenerator(uint2(group, target ^ 0x574e4549u), seed);')
        n = replace(n, "                int4 ranges = queries.prunedRanges(lf, i, y);", "                ++costRanges;\n                int4 ranges = queries.prunedRanges(lf, i, y);")
        n = replace(n, "                uint candidate = uint(y) * (3u * lf.params.frameDim.x) + n;", "                ++costAddresses;\n                uint candidate = uint(y) * (3u * lf.params.frameDim.x) + n;")
        n = replace(n, "                if (!(upperWeight > 0.f)) continue;", "                if (!(upperWeight > 0.f)) continue;\n                ++costPositive;")
        weight_call = "                float w = queries.weightFromAngularRow(q, pixel, wy, angularWeights);"
        assert n.count(weight_call) == 3  # Mutually exclusive multiround/weighted/ranked branches.
        n = n.replace(weight_call, "                ++costFullWeights;\n" + weight_call)
        n = replace(n, "if ((survivingRounds & (1u << round)) != 0) pool.rounds[round].insertWeightedKey(candidate, numerators[round] / w);", "if ((survivingRounds & (1u << round)) != 0) { ++costInserts; pool.rounds[round].insertWeightedKey(candidate, numerators[round] / w); }")
        values = "uint4 a = ssatCostA(); uint2 b = ssatCostB();"
    export = """
    // Sample 8,186 evenly distributed physical targets; collect after selection.
    if ((id % 1351u) == 0u)
    {
        VALUES
        uint ignored;
        gReSTIR.lfStatistics.InterlockedAdd(12, a.x, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(20, a.y, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(24, a.z, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(28, a.w, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(52, b.x, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(56, b.y, ignored);
        gReSTIR.lfStatistics.InterlockedAdd(60, 1u, ignored);
    }
""".replace("VALUES", values)
    r = replace(r, "    }\n#endif\n}\n#else\n[numthreads(64, 1, 1)]\nvoid buildJointPool", "    }\n#endif\n" + export + "}\n#else\n[numthreads(64, 1, 1)]\nvoid buildJointPool")
    return {"LFNeighbors.slang": n, "LFEPISelector.slang": e, "LFReuse.cs.slang": r}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rig = Investigation(args.output, resume=True)
    fields = ["identityTests", "inverseTests", "inverseFailures", "repeatedIdentityFailures", "reuseInverseTests", "reuseInverseFailures"]
    labels = {
        "EPI": ["bracketQueries", "gratingPeriodAttempts", "forwardPhaseChecks", "raceKeysThreeRounds", "duplicateComparisonsThreeRounds", "worstEntryComparisonsThreeRounds"],
        "SSAT": ["analyticRangeQueries", "enumeratedAddressesIncludingSelf", "positiveUpperWeightAddresses", "fullWeightEvaluations", "raceKeysThreeRounds", "heapInsertionAttemptsThreeRounds"]}
    report = {"diagnosticOnly": True, "timingsValid": False, "sampleStride": 1351, "methods": {}}
    try:
        for method, arm in [("EPI", "EPI-baseline"), ("SSAT", "SSAT-PrunedRace")]:
            rig.install("counts-" + method, patches(rig, method == "EPI"))
            rig.run("counts-" + method, arm=arm, profile=False)
            rows = []
            for s in read(rig.out / ("counts-" + method) / "samples.json"):
                st = s["statistics"]
                count = st["reuseIdentityFailures"]
                assert count == (11059200 + 1350) // 1351, count
                rows.append(dict(seed=s["seed"], sampledTargets=count,
                                 meanPerTarget={label: st[field] / count for label,field in zip(labels[method], fields)},
                                 rawCounts={label: st[field] for label,field in zip(labels[method], fields)}))
            report["methods"][method] = rows
            write_json(rig.out / "work-counts.json", report)
        report["complete"] = True
    finally:
        rig.restore()
        write_json(rig.out / "work-counts.json", report)
        rig.report.update(sharedRendererUnchanged=True, isolatedShadersRestored=True)
        write_json(rig.out / "report.json", rig.report)


if __name__ == "__main__":
    main()
