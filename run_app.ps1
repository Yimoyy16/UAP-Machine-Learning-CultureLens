$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$env:KERAS_HOME = Join-Path $ProjectDir ".keras"

function Get-PythonExe {
    $candidates = @(
        (Join-Path $ProjectDir ".venv\Scripts\python.exe"),
        "C:\Python314\python.exe",
        "python"
    )
    foreach ($c in $candidates) {
        if ($c -eq "python" -or (Test-Path $c)) {
            return $c
        }
    }
    return "python"
}

function Get-FreePort([int]$StartPort = 8501, [int]$EndPort = 8515) {
    for ($p = $StartPort; $p -le $EndPort; $p++) {
        $inUse = $false
        try {
            $conns = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
            foreach ($ep in $conns) {
                if ($ep.Port -eq $p) { $inUse = $true; break }
            }
        } catch {
            $inUse = $false
        }
        if (-not $inUse) { return $p }
    }
    return $StartPort
}

$PythonExe = Get-PythonExe
$Port = Get-FreePort -StartPort 8501 -EndPort 8515

if ($Port -ne 8501) {
    Write-Host "Port 8501 sedang digunakan. Menjalankan CulturaLens AI di port $Port..." -ForegroundColor Yellow
} else {
    Write-Host "Menjalankan CulturaLens AI di http://localhost:$Port ..." -ForegroundColor Cyan
}

Write-Host "Browser akan terbuka otomatis. Tekan Ctrl+C untuk menghentikan server." -ForegroundColor Gray
& $PythonExe -m streamlit run (Join-Path $ProjectDir "app.py") --server.port $Port --browser.gatherUsageStats false
if ($LASTEXITCODE -ne 0) {
    Write-Host "`nStreamlit berhenti dengan kode error $LASTEXITCODE." -ForegroundColor Red
    Read-Host "Tekan Enter untuk menutup"
}
