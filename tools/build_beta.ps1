<#
.SYNOPSIS
    Đóng gói Berry AI (Windows onedir) bằng PyInstaller từ berry.spec.

.EXAMPLE
    .\tools\build_beta.ps1
    .\tools\build_beta.ps1 -IncludeOpenCV -BundleModels -Clean
#>
[CmdletBinding()]
param(
    [switch]$IncludeOpenCV,
    [switch]$BundleModels,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RootDir ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "[Berry Build] Kiểm tra PyInstaller trong $PythonExe ..."
& $PythonExe -m PyInstaller --version 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Chưa cài PyInstaller trong môi trường Python này. Hãy cài trước bằng lệnh:`n  $PythonExe -m pip install pyinstaller"
    exit 1
}

Push-Location $RootDir
try {
    if ($Clean) {
        foreach ($dir in @("build", "dist")) {
            $target = Join-Path $RootDir $dir
            if (Test-Path $target) {
                Write-Host "[Berry Build] Đang dọn thư mục cũ: $dir"
                Remove-Item -LiteralPath $target -Recurse -Force
            }
        }
    }

    $env:BERRY_INCLUDE_OPENCV = if ($IncludeOpenCV) { "1" } else { "0" }
    $env:BERRY_BUNDLE_MODELS = if ($BundleModels) { "1" } else { "0" }
    Write-Host "[Berry Build] BERRY_INCLUDE_OPENCV=$($env:BERRY_INCLUDE_OPENCV), BERRY_BUNDLE_MODELS=$($env:BERRY_BUNDLE_MODELS)"

    & $PythonExe -m PyInstaller --noconfirm --clean "berry.spec"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "PyInstaller build thất bại (exit code $LASTEXITCODE)."
        exit $LASTEXITCODE
    }

    $DistDir = Join-Path $RootDir "dist\Berry"
    $ExePath = Join-Path $DistDir "Berry.exe"
    if (-not (Test-Path $ExePath)) {
        Write-Error "Không tìm thấy tệp kết quả: $ExePath"
        exit 1
    }

    $TotalBytes = (Get-ChildItem -LiteralPath $DistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $TotalMB = [math]::Round($TotalBytes / 1MB, 2)
    Write-Host "`n[Berry Build] THÀNH CÔNG: $ExePath"
    Write-Host "[Berry Build] Tổng dung lượng dist\Berry: $TotalMB MB"

    Write-Host "`nTop 10 thư mục/tệp lớn nhất trong dist\Berry:"
    Get-ChildItem -LiteralPath $DistDir | ForEach-Object {
        $sz = if ($_.PSIsContainer) {
            (Get-ChildItem -LiteralPath $_.FullName -Recurse -File | Measure-Object -Property Length -Sum).Sum
        } else {
            $_.Length
        }
        [PSCustomObject]@{
            Name = $_.Name
            SizeMB = [math]::Round($sz / 1MB, 2)
        }
    } | Sort-Object -Property SizeMB -Descending | Select-Object -First 10 | Format-Table -AutoSize
}
finally {
    Pop-Location
}
