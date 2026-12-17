<#
.SYNOPSIS
    Siết quyền NTFS ACL cho thư mục dữ liệu cá nhân của Berry AI (tài khoản hiện tại + SYSTEM + Administrators).

.DESCRIPTION
    Script hỗ trợ khắc phục P4-DATA-01 với các lớp kiểm tra an toàn đầy đủ:
    - Kiểm tra thư mục tồn tại và từ chối chạy trên thư mục gốc ổ đĩa.
    - Quét toàn bộ cây thư mục để phát hiện Reparse Point (symlink/junction) trước khi chạy /T.
    - Hiển thị quyền NTFS hiện tại, tài khoản hiện tại (kèm SID) và cảnh báo các SID chưa phân giải.
    - Tự động sao lưu ACL hiện tại bằng ``icacls /save`` và xác minh file backup hợp lệ (tồn tại, > 0 byte) trước khi thay đổi.
    - Kiểm tra ``$LASTEXITCODE`` sau MỌI lệnh ``icacls`` để dừng ngay nếu có lỗi.
    - Hỗ trợ chế độ ``-WhatIf`` (dry-run) để kiểm tra trước mà không sửa quyền.
    - Giữ quyền Full Control cho tài khoản Windows hiện tại, NT AUTHORITY\SYSTEM và BUILTIN\Administrators.
    - Không xóa hoặc di chuyển bất kỳ file dữ liệu nào.
    - Hỗ trợ ``-RestoreBackup <path>`` (khôi phục đúng thư mục cha cho ``icacls /restore``) và ``-RestoreInherited``.

.EXAMPLE
    # Xem trước thay đổi (dry-run, không sửa quyền):
    .\tools\secure_data_acl.ps1 -DataDir "D:\AI Chat\berry_face\berry\data" -WhatIf

.EXAMPLE
    # Áp dụng siết quyền (tự sao lưu & xác minh backup trước):
    .\tools\secure_data_acl.ps1 -DataDir "D:\AI Chat\berry_face\berry\data"

.EXAMPLE
    # Khôi phục từ bản sao lưu ACL:
    .\tools\secure_data_acl.ps1 -DataDir "D:\AI Chat\berry_face\berry\data" -RestoreBackup "reports\full_audit_evidence\data_acl_backup.txt"

.EXAMPLE
    # Khôi phục quyền kế thừa ban đầu:
    .\tools\secure_data_acl.ps1 -DataDir "D:\AI Chat\berry_face\berry\data" -RestoreInherited
#>
[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = 'High')]
param(
    [Parameter(Mandatory = $false)]
    [string]$DataDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "data"),

    [Parameter(Mandatory = $false)]
    [string]$BackupFile = "",

    [Parameter(Mandatory = $false)]
    [string]$RestoreBackup = "",

    [Parameter(Mandatory = $false)]
    [switch]$RestoreInherited
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-Icacls {
    param(
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments,
        [switch]$Quiet
    )
    $output = & icacls @Arguments 2>&1
    $code = $LASTEXITCODE
    if (-not $Quiet -and $output) {
        $output | ForEach-Object { Write-Host $_ }
    }
    if ($code -ne 0) {
        $detail = ($output | Out-String).Trim()
        throw "Lệnh icacls thất bại (exit code $code): icacls $($Arguments -join ' ')`n$detail"
    }
    return $output
}

function Find-ReparsePoints {
    param([Parameter(Mandatory = $true)][string]$RootDir)
    $hits = New-Object System.Collections.Generic.List[string]
    $rootItem = Get-Item -LiteralPath $RootDir -Force
    if ($rootItem.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
        $hits.Add($rootItem.FullName)
    }
    Get-ChildItem -LiteralPath $RootDir -Recurse -Force -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
            $hits.Add($_.FullName)
        }
    }
    return $hits
}

function Test-AclBackupFile {
    param(
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $false)][string]$ExpectedLeaf = ""
    )
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $false
    }
    $info = Get-Item -LiteralPath $Path
    if ($info.Length -le 0) {
        return $false
    }
    if ($ExpectedLeaf) {
        try {
            $firstLine = (Get-Content -LiteralPath $Path -Encoding Unicode -TotalCount 1 -ErrorAction Stop)
            if (-not $firstLine -or $firstLine.Trim() -ine $ExpectedLeaf) {
                return $false
            }
        } catch {
            return $false
        }
    }
    return $true
}

if (-not (Test-Path -LiteralPath $DataDir -PathType Container)) {
    Write-Error "Thư mục dữ liệu không tồn tại: $DataDir"
    exit 1
}

$resolved = (Resolve-Path -LiteralPath $DataDir).Path
$rootPath = [System.IO.Path]::GetPathRoot($resolved)
if ($resolved.TrimEnd('\') -ieq $rootPath.TrimEnd('\')) {
    Write-Error "TỪ CHỐI: Không được phép thay đổi ACL trên thư mục gốc ổ đĩa ($resolved)."
    exit 1
}

$reparseHits = @(Find-ReparsePoints -RootDir $resolved)
if ($reparseHits.Count -gt 0) {
    Write-Error ("TỪ CHỐI: Phát hiện Reparse Point (symlink/junction) trong cây thư mục, dừng để tránh thay đổi ACL ngoài ý muốn:`n" + ($reparseHits -join "`n"))
    exit 1
}

$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent()
$currentUser = $identity.Name
$currentSid = $identity.User.Value
if (-not $currentUser -or -not $currentSid) {
    Write-Error "TỪ CHỐI: Không xác định được tài khoản hoặc SID người dùng hiện tại."
    exit 1
}

Write-Host "=== Tài khoản thực thi: $currentUser (SID: $currentSid) ===" -ForegroundColor Cyan
Write-Host "=== Quyền NTFS hiện tại của: $resolved ===" -ForegroundColor Cyan
$beforeAcl = Invoke-Icacls -Arguments @($resolved)

$beforeText = ($beforeAcl | Out-String)
if ($beforeText -match "S-1-5-21-|S-1-4-|CodexSandboxUsers") {
    Write-Host "CẢNH BÁO: Phát hiện SID đặc biệt hoặc nhóm sandbox trong ACL hiện tại. Hãy chạy script trên PowerShell Windows bình thường (ngoài sandbox) sau khi đã đóng Berry." -ForegroundColor Yellow
}

if ($RestoreBackup) {
    $leafName = Split-Path -Leaf $resolved
    if (-not (Test-AclBackupFile -Path $RestoreBackup -ExpectedLeaf $leafName)) {
        Write-Error "File sao lưu ACL không tồn tại, rỗng hoặc không khớp thư mục mục tiêu ('$leafName'): $RestoreBackup"
        exit 1
    }
    $resolvedBackup = (Resolve-Path -LiteralPath $RestoreBackup).Path
    $parentDir = Split-Path -Parent $resolved
    if ($PSCmdlet.ShouldProcess($resolved, "Khôi phục ACL từ bản sao lưu $resolvedBackup vào thư mục cha $parentDir")) {
        Invoke-Icacls -Arguments @($parentDir, "/restore", $resolvedBackup, "/C") | Out-Null
        Write-Host "Đã khôi phục ACL từ $resolvedBackup cho $resolved" -ForegroundColor Green
        Invoke-Icacls -Arguments @($resolved) | Out-Null
    }
    exit 0
}

if ($RestoreInherited) {
    if ($PSCmdlet.ShouldProcess($resolved, "Khôi phục quyền NTFS kế thừa (icacls /reset /T)")) {
        Invoke-Icacls -Arguments @($resolved, "/reset", "/T", "/C") | Out-Null
        Write-Host "Đã khôi phục quyền kế thừa cho: $resolved" -ForegroundColor Green
        Invoke-Icacls -Arguments @($resolved) | Out-Null
    }
    exit 0
}

if (-not $BackupFile) {
    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $BackupFile = Join-Path (Split-Path -Parent $resolved) "reports\acl_backup_$stamp.txt"
}

Write-Host "`nTài khoản sẽ được giữ quyền Full Control: $currentUser ($currentSid), NT AUTHORITY\SYSTEM và BUILTIN\Administrators" -ForegroundColor Yellow
Write-Host "File sao lưu ACL trước thay đổi: $BackupFile" -ForegroundColor Yellow

if ($PSCmdlet.ShouldProcess($resolved, "Sao lưu ACL sang $BackupFile, xác minh backup, tắt kế thừa NTFS và chỉ cấp quyền cho $currentUser + SYSTEM + Administrators")) {
    $bakDir = Split-Path -Parent $BackupFile
    if ($bakDir -and -not (Test-Path -LiteralPath $bakDir)) {
        New-Item -ItemType Directory -Force -Path $bakDir | Out-Null
    }
    Invoke-Icacls -Arguments @($resolved, "/save", $BackupFile, "/T", "/C") -Quiet | Out-Null
    if (-not (Test-AclBackupFile -Path $BackupFile)) {
        Write-Error "Bản sao lưu ACL không hợp lệ hoặc rỗng tại $BackupFile — dừng thay đổi để đảm bảo an toàn."
        exit 1
    }
    Invoke-Icacls -Arguments @(
        $resolved,
        "/inheritance:r",
        "/grant:r",
        "${currentUser}:(OI)(CI)F",
        "NT AUTHORITY\SYSTEM:(OI)(CI)F",
        "BUILTIN\Administrators:(OI)(CI)F"
    ) | Out-Null
    Invoke-Icacls -Arguments @(
        (Join-Path $resolved "*"),
        "/reset",
        "/T",
        "/C"
    ) | Out-Null

    $null = Get-ChildItem -LiteralPath $resolved -ErrorAction Stop | Select-Object -First 1
    $sampleFile = Get-ChildItem -LiteralPath $resolved -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($sampleFile) {
        $fs = [System.IO.File]::OpenRead($sampleFile.FullName)
        $fs.Close()
    }

    Write-Host "`n=== Quyền NTFS sau khi siết chặt ===" -ForegroundColor Green
    Invoke-Icacls -Arguments @($resolved) | Out-Null
    Write-Host "`nKhôi phục từ backup: .\tools\secure_data_acl.ps1 -DataDir `"$resolved`" -RestoreBackup `"$BackupFile`"" -ForegroundColor Cyan
    Write-Host "Hoặc khôi phục kế thừa: .\tools\secure_data_acl.ps1 -DataDir `"$resolved`" -RestoreInherited" -ForegroundColor Cyan
}
