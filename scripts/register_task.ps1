<#
.SYNOPSIS
    Register or remove a Windows Task Scheduler job for downloads-organizer (Downloads or Screenshots).

.DESCRIPTION
    Creates a silent background task (using pythonw.exe so no console window flashes)
    that runs downloads-organizer automatically on a Daily, EveryNDays, or Weekly schedule,
    with StartWhenAvailable enabled so missed runs execute as soon as your PC wakes up.

.EXAMPLE
    .\scripts\register_task.ps1
    Registers a daily DownloadsOrganizer task at 20:00.

.EXAMPLE
    .\scripts\register_task.ps1 -TaskName "ScreenshotsOrganizer" -ConfigFile "screenshots_config.json" -Schedule EveryNDays -DaysInterval 3 -Time "20:00"
    Registers ScreenshotsOrganizer to run every 3 days at 20:00.

.EXAMPLE
    .\scripts\register_task.ps1 -TaskName "ScreenshotsOrganizer" -Uninstall
#>
[CmdletBinding()]
param(
    [string]$TaskName = "DownloadsOrganizer",
    [string]$ConfigFile = "config.json",
    [ValidateSet("Daily", "EveryNDays", "Weekly")]
    [string]$Schedule = "Daily",
    [ValidateRange(1, 365)]
    [int]$DaysInterval = 3,
    [DayOfWeek]$DayOfWeek = [DayOfWeek]::Sunday,
    [string]$Time = "20:00",
    [switch]$DryRunOnly,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"

if ($Uninstall) {
    $existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($null -eq $existing) {
        Write-Host "Scheduled task '$TaskName' does not exist."
        exit 0
    }
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed scheduled task '$TaskName'."
    exit 0
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PythonW = Join-Path $RepoRoot ".venv\Scripts\pythonw.exe"
$ConfigPath = if ([System.IO.Path]::IsPathRooted($ConfigFile)) {
    $ConfigFile
} else {
    Join-Path $RepoRoot $ConfigFile
}

if (-not (Test-Path $PythonW)) {
    throw "Could not find virtual environment pythonw.exe at: $PythonW"
}
if (-not (Test-Path $ConfigPath)) {
    throw "Could not find config file at: $ConfigPath"
}

$ModeFlag = if ($DryRunOnly) { "" } else { "--apply" }
$Arguments = "-m downloads_organizer.cli organize $ModeFlag --config `"$ConfigPath`"".Trim()

$Action = New-ScheduledTaskAction -Execute $PythonW -Argument $Arguments -WorkingDirectory $RepoRoot

if ($Schedule -eq "Daily") {
    $Trigger = New-ScheduledTaskTrigger -Daily -At $Time
    $ScheduleLabel = "Daily at $Time"
} elseif ($Schedule -eq "EveryNDays") {
    $Trigger = New-ScheduledTaskTrigger -Daily -DaysInterval $DaysInterval -At $Time
    $ScheduleLabel = "Every $DaysInterval day(s) at $Time"
} else {
    $Trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $DayOfWeek -At $Time
    $ScheduleLabel = "Weekly ($DayOfWeek) at $Time"
}

$Settings = New-ScheduledTaskSettingsSet `
    -StartWhenAvailable `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 15) `
    -MultipleInstances IgnoreNew

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "Automated organizer task ($TaskName) using $ConfigFile." `
    -Force | Out-Null

Write-Host "Registered scheduled task '$TaskName' ($ScheduleLabel)."
Write-Host "Config  : $ConfigPath"
Write-Host "Command : $PythonW $Arguments"
Write-Host "Tip: Test it immediately with: Start-ScheduledTask -TaskName '$TaskName'"
