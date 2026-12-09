# Windows memory watchdog + telemetry (used for every desktop run of the campaign).
# Every 5 s: available RAM, commit, commit limit, standby, GPU memory, and the engine processes' working set / private bytes
# -> <LogDir>\memwatch.csv. Stops inference engines (strata, basalt*, llama-*) when available RAM < MinAvailGiB or commit
# headroom < MinCommitGiB, logging to memguard.log. Runs until <LogDir>\memwatch.stop exists.
# NOTE: this stops every process with those names. For a single server use watchdog.py --pidfile (PID-targeted).
#   powershell -ExecutionPolicy Bypass -File memwatch_windows.ps1 -LogDir D:\qwen4\logs [-MinAvailGiB 2.5] [-MinCommitGiB 1.5]
param([string]$LogDir = (Join-Path $PSScriptRoot '..\..\logs'), [double]$MinAvailGiB = 2.5, [double]$MinCommitGiB = 1.5)
New-Item -ItemType Directory -Force $LogDir | Out-Null
$log = Join-Path $LogDir 'memwatch.csv'; $guard = Join-Path $LogDir 'memguard.log'; $stop = Join-Path $LogDir 'memwatch.stop'
if (!(Test-Path $log)) { 'time,avail_gib,commit_gib,limit_gib,standby_gib,gpu_mib,engine,engine_ws_gib,engine_priv_gib' | Out-File $log -Encoding ascii }
$ctr = '\Memory\Available MBytes','\Memory\Committed Bytes','\Memory\Commit Limit','\Memory\Standby Cache Normal Priority Bytes'
while (!(Test-Path $stop)) {
  try {
    $c = (Get-Counter $ctr -ErrorAction Stop).CounterSamples
    $avail = $c[0].CookedValue / 1024; $commit = $c[1].CookedValue / 1GB; $limit = $c[2].CookedValue / 1GB; $standby = $c[3].CookedValue / 1GB
    $gpu = (& nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) -join ''
    $eng = Get-Process strata, strata-q4-lite, basalt, basalt-bench, llama-perplexity, llama-server, llama-bench -ErrorAction SilentlyContinue
    $ename = ($eng | % Name) -join '+'; $ews = (($eng | Measure WorkingSet64 -Sum).Sum) / 1GB; $epr = (($eng | Measure PrivateMemorySize64 -Sum).Sum) / 1GB
    '{0},{1:N2},{2:N2},{3:N2},{4:N2},{5},{6},{7:N2},{8:N2}' -f (Get-Date -f 'HH:mm:ss'), $avail, $commit, $limit, $standby, $gpu, $ename, $ews, $epr | Out-File -Append $log -Encoding ascii
    if ($eng -and (($avail -lt $MinAvailGiB) -or (($limit - $commit) -lt $MinCommitGiB))) {
      "$(Get-Date -f s) MEMGUARD avail=$([math]::Round($avail,2)) GiB headroom=$([math]::Round($limit-$commit,2)) GiB -> stopping $ename" | Out-File -Append $guard
      $eng | Stop-Process -Force
    }
  } catch { }
  Start-Sleep 5
}
