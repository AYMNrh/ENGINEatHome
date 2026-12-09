<#
Register (or remove) two Windows Task Scheduler tasks that host Qwen4 on this PC:

  Qwen4-Mode     python multi_serve.py supervise <MODE.json> --api-key-file <backend key>
                 (brings the operating mode up, restarts a crashed engine up to 3 times after verifying its GPU
                 memory was released, stops everything cleanly when the task is ended via "qwen4.cmd stop-all")
  Qwen4-Gateway  python gateway.py --config <gateway.json>        (optional; the single client endpoint on 8080)

Both start at YOUR log-on (CUDA under WDDM works best in an interactive session), run without a time limit, and
are restarted by Task Scheduler if the run fails. Output goes to <LogDir>\qwen4-mode.task.log / qwen4-gateway.task.log.

DEFAULT IS A PLAN: it prints what it would register. Add -Register to act, -Unregister to remove both tasks.
It never changes drivers, power limits, firewall rules or BIOS settings, and never stores a key: the key stays in
the key file you pass (create it with ..\new_api_key.py).

  powershell -ExecutionPolicy Bypass -File register_tasks.ps1 -Kit D:\qwen4\kit -Mode D:\qwen4\kit\skills\multi-gpu-optimization\profiles\example-configurations\dual-gpu-independent-gsq.json -BackendKey D:\qwen4\secrets\backend-key.txt -GatewayConfig D:\qwen4\gateway.json
  ... -Register
  ... -Unregister
#>
param(
  [Parameter(Mandatory = $true)][string]$Kit,
  [string]$Mode,
  [string]$BackendKey,
  [string]$GatewayConfig,
  [string]$Python = "python",
  [string]$LogDir,
  [switch]$Register,
  [switch]$Unregister
)
$ErrorActionPreference = "Stop"
if (-not $LogDir) { $LogDir = [IO.Path]::Combine($Kit, "logs") }
$names = @("Qwen4-Mode", "Qwen4-Gateway")

if ($Unregister) {
  foreach ($n in $names) {
    if (Get-ScheduledTask -TaskName $n -ErrorAction SilentlyContinue) {
      Write-Host "removing task $n (run 'qwen4.cmd stop-all' first so the engines are stopped and GPU memory is released)"
      Unregister-ScheduledTask -TaskName $n -Confirm:$false
    }
  }
  return
}

$tasks = @()
if ($Mode) {
  if (-not (Test-Path $Mode)) { Write-Warning "mode file not found: $Mode" }
  $ms = [IO.Path]::Combine($Kit, "scripts\launch\multi_serve.py")
  $keyArg = ""
  if ($BackendKey) { $keyArg = " --api-key-file `"$BackendKey`"" }
  $tasks += @{ Name = "Qwen4-Mode"; Cmd = "`"$Python`" `"$ms`" supervise `"$Mode`"$keyArg"; Log = ([IO.Path]::Combine($LogDir, "qwen4-mode.task.log")) }
}
if ($GatewayConfig) {
  if (-not (Test-Path $GatewayConfig)) { Write-Warning "gateway config not found: $GatewayConfig" }
  $gw = [IO.Path]::Combine($Kit, "scripts\gateway\gateway.py")
  $tasks += @{ Name = "Qwen4-Gateway"; Cmd = "`"$Python`" `"$gw`" --config `"$GatewayConfig`""; Log = ([IO.Path]::Combine($LogDir, "qwen4-gateway.task.log")) }
}
if ($tasks.Count -eq 0) { throw "nothing to do: pass -Mode and/or -GatewayConfig" }

$settings = New-ScheduledTaskSettingsSet -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 2) `
  -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew
$trigger = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited

foreach ($t in $tasks) {
  $taskArgs = "/c `"set LOG_DIR=$LogDir&& $($t.Cmd) >> `"$($t.Log)`" 2>&1`""
  Write-Host "`n$($t.Name):`n  cmd.exe $taskArgs`n  trigger: at log-on of $env:USERNAME; no time limit; restart 3x every 2 min if the run fails"
  if ($Register) {
    New-Item -ItemType Directory -Force $LogDir | Out-Null
    $action = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $taskArgs -WorkingDirectory $Kit
    Register-ScheduledTask -TaskName $t.Name -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force | Out-Null
    Write-Host "  registered. Start now: Start-ScheduledTask -TaskName $($t.Name)"
  }
}
if (-not $Register) { Write-Host "`nPLAN ONLY. Re-run with -Register to create the tasks." }
Write-Host "`nStop cleanly with 'qwen4.cmd stop-all' (multi_serve down = engines stopped + GPU memory verified released, THEN the tasks end)."
Write-Host "Ending the task alone (Task Scheduler 'End') kills only the supervisor; the engines keep running until 'multi_serve.py down'."
