"""Run the eight-seed Falcor 9 equal-time benchmark with SSAT cutoff two
and PositionNormal compatibility-guided PrunedRace selection.

The change is isolated to LFSSAT.slang, deployed before the campaign and
restored in a finally block. The accepted benchmark controller supplies all
timing, PT matching, scoring, and audit rules.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "Source/Modules/ReSTIRPathTracing/LFSSAT.slang"
SHADER = ROOT / "build/windows-ninja-msvc/bin/Release/shaders/ReSTIRPathTracing/LFSSAT.slang"
BUILD = ROOT / "build/run-gris-pt-build.bat"
CONTROLLER = ROOT / "tests/light_field/gris_1_tree_equal_time.py"
PROTOCOL = ROOT / "docs/light_field/GRIS_1_TREE_U2_COMPAT_EQUAL_TIME_PROTOCOL.md"
OUTPUT = Path(r"D:\Falcor9-Benchmarks\gris_1tree_u2_compat_equal_time")
OLD = b"float2 support = saturate(float2(phase - 6.f / views, phase + 6.f / views));"
NEW = b"float2 support = saturate(float2(phase - 2.f / views, phase + 2.f / views));"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(folder: Path, label: str) -> None:
    SOURCE.touch()  # The timestamp gate must not leave the prior shader deployed.
    log = folder / f"build-{label}.log"
    with log.open("w", encoding="utf-8") as stream:
        p = subprocess.run([str(BUILD)], cwd=ROOT, stdout=stream,
                           stderr=subprocess.STDOUT, timeout=180)
    if p.returncode or sha(SOURCE) != sha(SHADER):
        raise RuntimeError(f"Shader build/deployment failed; see {log}")


def main() -> int:
    original = SOURCE.read_bytes()
    if original.count(OLD) != 1 or NEW in original or sha(SOURCE) != sha(SHADER):
        raise RuntimeError("Expected the deployed six-view SSAT source before this run")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    work = OUTPUT / ("orchestration-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    work.mkdir(exist_ok=False)
    shutil.copy2(SOURCE, work / "LFSSAT-six.slang")
    shutil.copy2(Path(__file__), work / Path(__file__).name)
    shutil.copy2(PROTOCOL, work / PROTOCOL.name)
    campaign = None
    failure = None
    try:
        SOURCE.write_bytes(original.replace(OLD, NEW))
        build(work, "u2")
        shutil.copy2(SOURCE, work / "LFSSAT-two.slang")
        with (work / "controller.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, str(CONTROLLER), "run",
                                        "--output-root", str(OUTPUT),
                                        "--ssat-compatibility", "PositionNormal"], cwd=ROOT,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, bufsize=1)
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
                if line.startswith("ACCEPTED "):
                    campaign = Path(line.removeprefix("ACCEPTED ").strip())
            code = process.wait()
        if code or campaign is None or not campaign.is_dir():
            raise RuntimeError(f"Equal-time controller failed; see {work / 'controller.log'}")
        for name in ("LFSSAT-six.slang", "LFSSAT-two.slang", Path(__file__).name,
                     PROTOCOL.name, "build-u2.log", "controller.log"):
            shutil.copy2(work / name, campaign / name)
        result = json.loads((campaign / "results.json").read_text())
        if json.loads((campaign / "manifest.json").read_text())["status"] != "accepted":
            raise AssertionError("Controller did not accept the benchmark")
        if result["initialTrees"] != 1 or result["ptTotalSPP"] <= 0:
            raise AssertionError("Unexpected benchmark result")
        if json.loads((campaign / "source-settings.json").read_text())["baseConfiguration"]["options"]["lightFieldOptions"]["ssatCompatibility"] != "PositionNormal":
            raise AssertionError("Compatibility mode was not frozen in the campaign")
    except BaseException as error:
        failure = repr(error)
        raise
    finally:
        SOURCE.write_bytes(original)
        build(work, "restore-six")
        audit = dict(status="restored", campaign=str(campaign) if campaign else None,
                     failure=failure, originalSha256=hashlib.sha256(original).hexdigest(),
                     restoredSourceSha256=sha(SOURCE), restoredDeployedSha256=sha(SHADER),
                     variantSourceSha256=hashlib.sha256(original.replace(OLD, NEW)).hexdigest())
        (work / "restoration.json").write_text(json.dumps(audit, indent=2) + "\n")
        if campaign:
            shutil.copy2(work / "restoration.json", campaign / "restoration.json")
            shutil.copy2(work / "build-restore-six.log", campaign / "build-restore-six.log")
        if audit["restoredSourceSha256"] != audit["originalSha256"] or \
                audit["restoredDeployedSha256"] != audit["originalSha256"]:
            raise RuntimeError(f"Six-view restoration failed: {work}")
    print("BENCHMARK", campaign, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
