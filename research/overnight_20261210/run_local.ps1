param([Parameter(Mandatory)][string]$Script,[Parameter(ValueFromRemainingArguments)][string[]]$Arguments)
$ErrorActionPreference='Stop'
$env:PYTHONUTF8='1'
$env:PYTHONPATH="$env:TEMP/swb-torch-cu121-py312;$env:TEMP/swb-overnight-py312-deps"
if (-not $env:SWB_CORE_ROOT) { $env:SWB_CORE_ROOT='C:/Users/Lenovo/.codex/worktrees/overnight-20261210/swb-core' }
py -3.12 -B $Script @Arguments
exit $LASTEXITCODE
