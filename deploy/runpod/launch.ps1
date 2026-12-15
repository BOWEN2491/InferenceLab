param(
    [Parameter(Mandatory)][ValidateSet('preflight','run','watch','recheck')][string]$Mode,
    [Parameter(Mandatory)][string]$RunDir,
    [Parameter(Mandatory)][ValidatePattern('^[a-f0-9]{64}$')][string]$PlanSha256,
    [string]$Python = (Join-Path $PSScriptRoot '../../.venv/Scripts/python.exe')
)
$ErrorActionPreference = 'Stop'
$RunDir = (Resolve-Path -LiteralPath $RunDir).Path
$controller = Join-Path $PSScriptRoot 'controller.py'
$plan = Join-Path $RunDir 'launch-plan.json'
if ((Get-FileHash -LiteralPath $plan -Algorithm SHA256).Hash -ne $PlanSha256) { throw 'Plan hash mismatch' }
$sealed = Get-Content -Raw -LiteralPath $plan | ConvertFrom-Json
if ((Get-FileHash -LiteralPath $controller -Algorithm SHA256).Hash -ne $sealed.controller_sha256) {
    throw 'Prepared controller hash mismatch'
}
if ((Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash -ne $sealed.launcher_sha256) {
    throw 'Prepared launcher hash mismatch'
}
$arguments = @('-B', $controller, $Mode, '--run-dir', $RunDir, '--plan-sha256', $PlanSha256.ToLowerInvariant())
. (Join-Path $env:USERPROFILE '.inferencelab/credentials/RunPod-Credential.ps1')
exit (Invoke-InferenceLabRunPodProcess -FilePath $Python -ArgumentList $arguments -WorkingDirectory $RunDir)
