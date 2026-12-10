# Keeps Windows from sleeping while experiments/results/logs/.running exists (no settings are changed:
# SetThreadExecutionState holds only for the lifetime of this process).
param([string]$Flag = "experiments/results/logs/.running")
$api = Add-Type -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);' -Name Power -Namespace KeepAwake -PassThru
$null = $api::SetThreadExecutionState([uint32]2147483649)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
while (Test-Path $Flag) { Start-Sleep -Seconds 30 }
$null = $api::SetThreadExecutionState([uint32]2147483648)  # ES_CONTINUOUS: back to normal
