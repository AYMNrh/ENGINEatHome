# Kill strata.exe if available RAM drops under 3 GB (desktop 1M runs). Exits when no strata.exe for 15 min.
$idle = 0
while ($idle -lt 900) {
  $s = Get-Process strata -ErrorAction SilentlyContinue
  if ($s) { $idle = 0
    $avail = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
    if ($avail -lt 3.0) { "$(Get-Date -f T) MEMGUARD avail=$([math]::Round($avail,2)) GB -> stopping strata" | Out-File -Append (Join-Path $env:QWEN4_LAB_ROOT 'winlogs/memguard.log'); $s | Stop-Process -Force }
  } else { $idle += 2 }
  Start-Sleep 2
}
