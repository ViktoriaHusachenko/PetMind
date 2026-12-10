# Resumes the v3 experiment queue from where it stopped (one call, no manual steps).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File experiments\resume_v3.ps1            # main plan
#   powershell -NoProfile -ExecutionPolicy Bypass -File experiments\resume_v3.ps1 -Plan verify
#
# Checks queue_state.json, writes to run_v3\resume.log where the queue continues, and starts
# experiments\run_v3_queue.py as a separate hidden Windows process that does not depend on this
# console or on a Claude Code session. A finished queue is left alone; a queue that is already
# running is detected by its lock and not started twice. -Wait keeps this script running until the
# queue process ends (used by the optional Task Scheduler task below).
#
# Optional autostart after a power cut (NOT registered automatically; the author decides):
#   register:
#     $a = New-ScheduledTaskAction -Execute "powershell.exe" -Argument '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "C:\Users\vikto\source\repos\petrec\experiments\resume_v3.ps1" -Wait'
#     $t = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
#     $s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero)
#     Register-ScheduledTask -TaskName "PetMind v3 resume" -Action $a -Trigger $t -Settings $s -Description "Resume the PetMind v3 experiment queue after logon if it is not finished"
#   remove:
#     Unregister-ScheduledTask -TaskName "PetMind v3 resume" -Confirm:$false
param(
    [ValidateSet("main", "verify")][string]$Plan = "main",
    [string]$Results = "",
    [double]$DeadlineHours = 36,
    [switch]$Wait
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if ($Plan -eq "main") {
    $RunDir = Join-Path $Root "experiments\results\run_v3"
} elseif ($Results) {
    $RunDir = Join-Path $Results "run_v3"
} else {
    $RunDir = Join-Path $Root "experiments\results_v3_verify\resumed\run_v3"
}
New-Item -ItemType Directory -Force $RunDir | Out-Null
$Log = Join-Path $RunDir "resume.log"
$State = Join-Path $RunDir "queue_state.json"

function Write-ResumeLog([string]$Message) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message" | Add-Content -Encoding utf8 $Log
    Write-Output $Message
}

if (Test-Path $State) {
    $s = Get-Content $State -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($s.finished_at) {
        Write-ResumeLog "plan ${Plan}: queue already finished at $($s.finished_at); nothing to do"
        exit 0
    }
    $jobs = $s.jobs.PSObject.Properties
    $done = @($jobs | Where-Object { $_.Value.status -eq "done" }).Count
    $running = @($jobs | Where-Object { $_.Value.status -eq "running" } | ForEach-Object { $_.Name })
    $next = @($jobs | Where-Object { $_.Value.status -ne "done" } | Select-Object -First 1 | ForEach-Object { $_.Name })
    $from = if ($running.Count) { "interrupted job $($running -join ', ')" } else { "next job $($next -join ', ')" }
    Write-ResumeLog "plan ${Plan}: resume requested; $done of $($jobs.Count) jobs done; continuing with $from"
} else {
    Write-ResumeLog "plan ${Plan}: no queue state yet; starting from the first job"
}

$Arguments = @("experiments/run_v3_queue.py", "--plan", $Plan, "--deadline-hours", "$DeadlineHours", "--detached")
if ($Results) { $Arguments += @("--results", $Results) }
$env:PYTHONIOENCODING = "utf-8"
# No -Redirect*: with redirection the new process would inherit the caller's console pipes and keep the
# caller waiting until the queue ends; the queue writes its own console log (run_v3\queue_console_*.log).
$Process = Start-Process -FilePath $Py -ArgumentList $Arguments -WorkingDirectory $Root -WindowStyle Hidden -PassThru
Write-ResumeLog "queue process started, pid $($Process.Id)"
if ($Wait) {
    $Process.WaitForExit()
    Write-ResumeLog "queue process $($Process.Id) ended with exit code $($Process.ExitCode)"
    exit $Process.ExitCode
}
