$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectDir

$env:KERAS_HOME = Join-Path $ProjectDir ".keras"
$PythonExe = if (Test-Path (Join-Path $ProjectDir ".venv\Scripts\python.exe")) {
    Join-Path $ProjectDir ".venv\Scripts\python.exe"
} elseif (Test-Path "C:\Python314\python.exe") {
    "C:\Python314\python.exe"
} else {
    "python"
}
$Cloudflared = Join-Path $ProjectDir ".tools\cloudflared.exe"

if (-not (Test-Path $Cloudflared)) {
    Write-Host "Mengunduh cloudflared.exe ke .tools\ ..." -ForegroundColor Yellow
    New-Item -ItemType Directory -Force -Path (Split-Path $Cloudflared) | Out-Null
    Invoke-WebRequest -Uri "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe" -OutFile $Cloudflared
}

function Test-StreamlitHealthy([int]$Port) {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/_stcore/health" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

$stProc = $null
$Port = 8501

if (Test-StreamlitHealthy -Port 8501) {
    Write-Host "Server Streamlit sudah aktif di http://localhost:8501. Menggunakan server yang sudah berjalan..." -ForegroundColor Cyan
} else {
    $conns = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners()
    $usedPorts = $conns | ForEach-Object { $_.Port }
    while ($usedPorts -contains $Port -and $Port -lt 8515) { $Port++ }

    Write-Host "Menyalakan CulturaLens AI di http://localhost:$Port ..." -ForegroundColor Cyan
    $stProc = Start-Process -FilePath $PythonExe -ArgumentList "-m","streamlit","run",(Join-Path $ProjectDir "app.py"),"--server.port","$Port","--server.headless","true","--browser.gatherUsageStats","false" -PassThru -WindowStyle Hidden

    $ready = $false
    for ($i = 0; $i -lt 30; $i++) {
        if (Test-StreamlitHealthy -Port $Port) { $ready = $true; break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        Write-Host "Server Streamlit tidak merespons tepat waktu." -ForegroundColor Red
        if ($stProc -and -not $stProc.HasExited) { Stop-Process -Id $stProc.Id -Force -ErrorAction SilentlyContinue }
        Read-Host "Tekan Enter untuk menutup"
        exit 1
    }
}

try {
    Write-Host "Membuka link publik Cloudflare Tunnel untuk port $Port (tekan Ctrl+C untuk berhenti)..." -ForegroundColor Green
    & $Cloudflared tunnel --url "http://localhost:$Port" --no-autoupdate
}
finally {
    if ($stProc -and -not $stProc.HasExited) {
        Stop-Process -Id $stProc.Id -Force -ErrorAction SilentlyContinue
    }
}
