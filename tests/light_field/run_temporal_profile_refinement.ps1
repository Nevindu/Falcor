param([Parameter(Mandatory=$true)][string]$RunDirectory)
$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$allocated = [IO.Path]::GetFullPath($RunDirectory)
if (-not $allocated.StartsWith('D:\Falcor9-Benchmarks\',[StringComparison]::OrdinalIgnoreCase) -or
    -not (Test-Path -LiteralPath $allocated -PathType Container)) { throw 'Supply an existing D: run allocated by benchmarks/manage.py.' }
$trial = Join-Path $allocated ('trial-' + (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ'))
$runtime = Join-Path $trial 'runtime'
$scratch = Join-Path $trial 'scratch'
$snapshots = Join-Path $trial 'sources'
$build = Join-Path $repo 'build/windows-ninja-msvc/bin/Release'
$topFiles = @(Get-ChildItem -LiteralPath $build -File | Where-Object { $_.Extension -eq '.dll' -or $_.Name -eq 'FalcorTest.exe' })
# exFAT can use very large clusters: account for allocated bytes, not just
# content lengths, and reserve room for fixtures, cache and catalog mirroring.
$cluster = [double](Get-Volume -DriveLetter D).AllocationUnitSize
if ($cluster -le 0) { throw 'Cannot determine D: allocation-unit size.' }
$sourceFiles = @($topFiles)
foreach ($name in @('D3D12','shaders','python','pythondist')) {
    $sourceFiles += @(Get-ChildItem -LiteralPath (Join-Path $build $name) -File -Recurse)
}
$requiredBytes = 512MB
foreach ($file in $sourceFiles) { $requiredBytes += [Math]::Ceiling([Math]::Max(1,$file.Length)/$cluster)*$cluster }
if ((Get-PSDrive D).Free -lt $requiredBytes) { throw "Insufficient D: space for the frozen runtime and evidence: need at least $requiredBytes bytes. No C: fallback." }
New-Item -ItemType Directory -Path $runtime,$scratch,$snapshots | Out-Null
$topFiles | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $runtime }
foreach ($name in @('D3D12','shaders','python','pythondist')) {
    Copy-Item -LiteralPath (Join-Path $build $name) -Destination $runtime -Recurse
}
$files = @(
    'Source/Modules/ReSTIRPathTracing/LFTemporalLookup.slang',
    'Source/Modules/ReSTIRPathTracing/LightFieldTypes.slang',
    'Source/Modules/ReSTIRPathTracing/LightField.cpp',
    'Source/Modules/ReSTIRPathTracing/LightField.h',
    'Source/Modules/ReSTIRPathTracing/ReSTIRPathTracingLF.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFTemporalLatticeTests.cpp',
    'Source/Tools/FalcorTest/Tests/Rendering/LFTemporalLatticeTests.cs.slang',
    'tests/light_field/run_temporal_profile_refinement.ps1'
)
$sourceHashes = foreach ($file in $files) {
    $source = Join-Path $repo $file
    Copy-Item -LiteralPath $source -Destination $snapshots
    @{ path=$file; sha256=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash }
}
$sourceHashes | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $trial 'source-hashes.json') -Encoding utf8
$binaryHashes = Get-ChildItem -LiteralPath $runtime -File | ForEach-Object {
    @{ name=$_.Name; sha256=(Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash }
}
$binaryHashes | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $trial 'binary-hashes.json') -Encoding utf8
@{
    purpose='Isolated temporal Profile address lookup; no renderer, scene, transport, or reservoir access'
    frameDim=@(1440,2560); viewCount=66; reverseViews=$false; lineCount=18.449; tanTilt=0.150359; offset=5.4876
    filter='Point'; interlacedViewMode='DiscreteNominal'; metric='Profile'; owningChannel=$true
    arms=@('seed12','refined','exhaustive'); scoringCap=96; seed=6449
    uniqueQueriesPerWorkload=65536; queriesPerDispatch=1048576; workloads=@('independent','near-center')
    warmupSecondsPerWorkload=1; blocks=12; batch=2; samplesPerArm=24
    timing='Direct D3D12 GPU timestamps; rotating forward/reverse arm order; compilation, uploads and readback excluded'
    reference='Exhaustive same-channel Profile search over the identical finite window, same discrete camera calibration and tie break'
    metricDefinitions=@{ agreement='Equal selected target ID'; ms='GPU milliseconds per 1048576-query dispatch' }
    build='Release; process-local _CL_=/Z7 and _LINK_=/DEBUG:NONE for installed PDB-manager mismatch'
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $trial 'settings.json') -Encoding utf8
$env:FALCOR_DEVMODE='0'
$env:TMP=$scratch
$env:TEMP=$scratch
$env:PYTHONDONTWRITEBYTECODE='1'
$env:LF_TEMPORAL_LOOKUP_PROFILE=$trial
$exe = Join-Path $runtime 'FalcorTest.exe'
Push-Location $runtime
try {
    & $exe --list-gpus > (Join-Path $trial 'device.txt') 2>&1
    & $exe --device-type d3d12 --test-case '^LightFieldTemporalLookupProfile' --xml-report (Join-Path $trial 'validation.xml') > (Join-Path $trial 'profile.log') 2>&1
    $code = $LASTEXITCODE
    [xml]$report = Get-Content -LiteralPath (Join-Path $trial 'validation.xml')
    $tests = @($report.SelectNodes('//testcase')).Count
    $failures = @($report.SelectNodes('//failure')).Count
    if ($code -ne 0 -or $tests -ne 1 -or $failures -ne 0) { throw "Lookup profile failed: exit=$code tests=$tests failures=$failures; see $trial" }
    @{ completedUtc=(Get-Date).ToUniversalTime().ToString('o'); exitCode=$code; tests=$tests; failures=$failures; scope='This lookup microbenchmark trial only' } |
        ConvertTo-Json | Set-Content -LiteralPath (Join-Path $trial 'completion.json') -Encoding utf8
    Write-Output "PROFILE_TRIAL $trial"
} finally { Pop-Location }
