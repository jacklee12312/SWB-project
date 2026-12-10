param([Parameter(Mandatory)][string]$Core, [ValidateSet('check','test','build')][string]$Target = 'build', [string]$BindingDestination)
$ErrorActionPreference='Stop'
$cache=Join-Path $env:TEMP 'swb-accept-4tfprd8'
$toolchain=Join-Path $cache 'rustup-home/toolchains/stable-x86_64-pc-windows-msvc/bin'
if (Test-Path $toolchain) {
    $env:Path=$toolchain+';'+$env:Path
    $env:CARGO_HOME=Join-Path $cache 'cargo-home'
}
$env:CARGO_TARGET_DIR=Join-Path $env:TEMP 'swb-overnight-20261210-target'
$env:PYO3_PYTHON=(py -3.12 -c 'import sys;print(sys.executable)')
Push-Location $Core
try {
    if ($Target -eq 'build') {
        cargo build --locked --release --features python
        if ($LASTEXITCODE -eq 0) {
            if (-not $BindingDestination) { $BindingDestination="$Core/python/swb_core.pyd" }
            Copy-Item -LiteralPath (Join-Path $env:CARGO_TARGET_DIR 'release/swb_core.dll') -Destination $BindingDestination -ErrorAction Stop
        }
    } elseif ($Target -eq 'test') { cargo test --locked } else { cargo check --locked --features python }
    exit $LASTEXITCODE
} finally { Pop-Location }
