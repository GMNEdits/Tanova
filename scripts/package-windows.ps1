param(
    [string]$Version,
    [switch]$SkipBuild,
    [switch]$RequireInstaller
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    if (!$Version) {
        $section = [regex]::Match((Get-Content Cargo.toml -Raw), '(?ms)^\[workspace\.package\]\s*(.*?)(?=^\[|\z)').Groups[1].Value
        $Version = [regex]::Match($section, '(?m)^version\s*=\s*"([^"]+)"').Groups[1].Value
    }
    if ($Version -notmatch '^\d+\.\d+\.\d+([-+][A-Za-z0-9.+-]+)?$') {
        throw "Invalid workspace version: $Version"
    }
    if (!$SkipBuild) {
        cargo build --locked --release -p tanova-app -p tanova-cli
        if ($LASTEXITCODE -ne 0) { throw 'Release build failed.' }
    }
    $release = Join-Path $root 'target/release'
    $dist = Join-Path $root 'dist'
    $name = "tanova-v$Version-windows-x86_64"
    New-Item -ItemType Directory -Force $dist | Out-Null
    $zip = Join-Path $dist "$name.zip"
    $files = @(
        (Join-Path $release 'tanova-app.exe')
        (Join-Path $release 'tanova-cli.exe')
        'assets/icons/tanova.ico'
        'LICENSE-MIT'
        'LICENSE-APACHE'
        'README.md'
        'CHANGELOG.md'
    )
    Compress-Archive -LiteralPath $files -DestinationPath $zip -Force
    $created = @($zip)
    $iscc = (Get-Command iscc.exe -ErrorAction SilentlyContinue).Source
    if (!$iscc) {
        foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:LOCALAPPDATA)) {
            if (!$base) { continue }
            foreach ($dir in @('Inno Setup 6', 'Programs/Inno Setup 6')) {
                $candidate = Join-Path $base "$dir/ISCC.exe"
                if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                    $iscc = $candidate
                    break
                }
            }
            if ($iscc) { break }
        }
    }
    if ($iscc) {
        & $iscc "/DAppVersion=$Version" "/DDistDir=$dist" "/DReleaseDir=$release" 'packaging/windows/tanova.iss'
        if ($LASTEXITCODE -ne 0) { throw 'Inno Setup compilation failed.' }
        $created += Join-Path $dist "$name-setup.exe"
    } elseif ($RequireInstaller) {
        throw 'Inno Setup 6 (iscc.exe) is required but was not found.'
    } else {
        Write-Host 'Inno Setup was not found. Built the portable ZIP only.'
    }
    $created | ForEach-Object {
        $entry = Get-FileHash -LiteralPath $_ -Algorithm SHA256
        '{0}  {1}' -f $entry.Hash.ToLowerInvariant(), (Split-Path -Leaf $_)
    } | Set-Content -LiteralPath (Join-Path $dist 'SHA256SUMS-windows.txt') -Encoding ascii
} finally {
    Pop-Location
}
