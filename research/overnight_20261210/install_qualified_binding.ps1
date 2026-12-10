param([Parameter(Mandatory)][string]$Worktree, [ValidateSet('pov9','pov91')][string]$Series='pov9')
$ErrorActionPreference='Stop'
$lab=$PSScriptRoot
$core=(Resolve-Path -LiteralPath $Worktree).Path
$priorSeries=if ($Series -eq 'pov91') { 'pov9' } else { 'v6' }
$testPattern=if ($Series -eq 'pov91') { 'test_private_fusion_phase.py' } else { 'test_post_lock_redraws.py' }
$tested=(Resolve-Path -LiteralPath (Join-Path $lab "raw/$Series-runtime/python/swb_core.pyd")).Path
$previous=(Resolve-Path -LiteralPath (Join-Path $lab "raw/$priorSeries-runtime/python/swb_core.pyd")).Path
$target=(Resolve-Path -LiteralPath (Join-Path $core 'python/swb_core.pyd')).Path
$qualification=Get-Content -LiteralPath (Join-Path $lab "raw/$Series-validation.json") -Raw | ConvertFrom-Json
$expected=$qualification.binding
$testedHash=(Get-FileHash -LiteralPath $tested).Hash.ToLowerInvariant()
$oldHash=(Get-FileHash -LiteralPath $previous).Hash.ToLowerInvariant()
$before=(Get-FileHash -LiteralPath $target).Hash.ToLowerInvariant()
if (-not $qualification.complete -or $testedHash -ne $expected) { throw 'Qualified native and source disagree' }
if ($before -ne $oldHash -and $before -ne $expected) { throw 'Worktree native differs from both archived versions' }
$branch=(git -C $core branch --show-current).Trim()
if ($branch -ne 'codex/overnight-20261210') { throw "Unexpected branch $branch" }
if ($before -ne $expected) {
    $tempFile=Join-Path (Split-Path -Parent $target) ('qualified-'+[guid]::NewGuid().ToString()+'.pyd')
    Copy-Item -LiteralPath $tested -Destination $tempFile
    try {
        if ((Get-FileHash -LiteralPath $tempFile).Hash.ToLowerInvariant() -ne $expected) { throw 'Staging copy differs' }
        [System.IO.File]::Move($tempFile,$target,$true)
    } finally {
        if (Test-Path -LiteralPath $tempFile) { Remove-Item -LiteralPath $tempFile }
    }
}
$env:PYTHONUTF8='1'
$env:PYTHONPATH=(Join-Path $core 'python')+';'+(Join-Path $env:TEMP 'swb-overnight-py312-deps')
$loaded=py -3.12 -B -c 'import json,pathlib,swb_core; print(json.dumps([str(pathlib.Path(swb_core.__file__).resolve()),swb_core.OBS_V8_SIZE,swb_core.OBS_V9_SIZE]))'
if ($LASTEXITCODE -ne 0) { throw 'Worktree native import failed' }
$info=$loaded|ConvertFrom-Json
if ($info[0] -ne $target -or $info[1] -ne 3172 -or $info[2] -ne 3174) { throw 'Unexpected installed ABI' }
$tests=Join-Path $core 'tests'
py -3.12 -B -m unittest discover -s $tests -p $testPattern -v *> (Join-Path $lab "raw/$Series-default-binding-tests.log")
if ($LASTEXITCODE -ne 0) { throw 'Default native behavioral test failed' }
$actual=(Get-FileHash -LiteralPath $target).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw 'Installed native differs' }
[ordered]@{utc=[DateTimeOffset]::UtcNow.ToString('o');worktree=$core;branch=$branch;path=$target;previous=$before;archived_previous=$oldHash;sha256=$actual;v8=$info[1];v9=$info[2];directed_tests="$Series-default-binding-tests.log"} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $lab "raw/$Series-default-binding.json") -Encoding utf8
Write-Output "Qualified worktree native installed, SHA256 $actual"
