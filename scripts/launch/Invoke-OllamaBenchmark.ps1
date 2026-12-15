#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutDir,
    [DateTimeOffset]$Deadline = [DateTimeOffset]::MaxValue,
    [string]$Experiments = 'E01,E04,E03,E05,E02'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..')).TrimEnd('\', '/')
$helpers = New-Module -ScriptBlock {
    param($Path)
    . $Path
    Export-ModuleMember -Function Assert-EvidencePath, Read-Record, Invoke-Native, Get-LiveProcess
} -ArgumentList (Join-Path $root 'scripts/lib/Common.ps1')
Import-Module $helpers
$OutDir = Assert-EvidencePath $OutDir $root
if (Test-Path -LiteralPath $OutDir) { throw 'Choose a new external evidence directory.' }
$monitorDir = Join-Path $OutDir 'monitor'
$results = Join-Path $OutDir 'results'
$python = Join-Path $root '.venv/Scripts/python.exe'
$compose = Join-Path $root 'deploy/ollama/compose.yaml'
$image = 'ollama/ollama:0.40.21@sha256:8079c3b9ed3c128e1eb2f5f59157f5ad895b7050eb8a9fcd4c06f496b282c3fd'
$container = 'inferencelab-ollama'
$pwsh = (Get-Process -Id $PID).Path
$docker = @((Get-Command docker.exe -CommandType Application).Source, '--context', 'desktop-linux')
$ownedDesktop = $false
$ownsContainer = $false
$monitor = $null
$runId = $null
$exitCode = 1

function Assert-HostProbes([switch]$DockerReady, [switch]$Armed) {
    if (-not $monitor -or $monitor.HasExited) { throw 'Ollama monitor exited.' }
    $state = Read-Record (Join-Path $monitorDir 'status.json')
    if (-not $state) { throw 'Missing Ollama monitor heartbeat.' }
    $age = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() - $state.unix_ms
    if (-not $runId -or $state.run_id -cne $runId -or $state.profile -cne 'ollama' -or
        $age -lt 0 -or $age -gt 2000 -or $state.tripped) { throw 'Ollama monitor identity, age, or protection fault.' }
    foreach ($role in 'supervisor', 'sampler') {
        $process = Get-LiveProcess $state[$role].pid $state[$role].start_ticks
        if (-not $process) { throw "Ollama monitor $role exited." }
        $process.Dispose()
    }
    $ages = @{ ram = 3; gpu = 2.5; disk = 3; paging = 3 }
    if ($DockerReady) { $ages.docker = 6 }
    $samples = @{}
    foreach ($name in $ages.Keys) {
        $sample = Read-Record (Join-Path $monitorDir "$name.latest.json")
        if (-not $sample) { throw "Missing Ollama $name probe." }
        $age = ([Diagnostics.Stopwatch]::GetTimestamp() - $sample.tick) / [double][Diagnostics.Stopwatch]::Frequency
        if ($sample.run_id -cne $runId -or -not $sample.ok -or $sample.consecutive -lt 3 -or $age -lt 0 -or $age -gt $ages[$name]) {
            throw "Ollama $name probe is stale, invalid or from another run."
        }
        $samples[$name] = $sample.value
    }
    if ($samples.ram.available_mib -lt 3072 -or $samples.gpu.used_mib -ge 500 -or $samples.disk.c_free_bytes -lt 30000000000) {
        throw "Ollama startup gate: RAM=$($samples.ram.available_mib) MiB, VRAM=$($samples.gpu.used_mib) MiB, C:=$($samples.disk.c_free_bytes) bytes."
    }
    if ($DockerReady -and -not $state.ready) { throw 'Ollama monitor is not ready.' }
    if ($Armed -and -not $state.inference_permit) { throw 'Ollama monitor has not granted inference.' }
    $samples.ram.available_mib
}

function Wait-Admission([switch]$DockerReady, [switch]$Armed) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        try { return Assert-HostProbes -DockerReady:$DockerReady -Armed:$Armed }
        catch { $reason = $_.Exception.Message }
        if ($monitor.HasExited -or (Test-Path -LiteralPath (Join-Path $monitorDir 'tripped'))) { break }
        Start-Sleep -Milliseconds 300
    } while ($timer.Elapsed.TotalSeconds -lt 25)
    throw "Ollama admission did not pass. $reason"
}

function Set-Marker([string]$Name) {
    [IO.File]::WriteAllText((Join-Path $monitorDir $Name), '')
}

function Get-ProjectContainer {
    $identity = Invoke-Native $docker @('ps', '-a', '--filter', "name=^/$container$", '--format',
        '{{.Names}}|{{.Label "com.docker.compose.project"}}|{{.Label "com.docker.compose.service"}}') 5000
    if ($identity -and $identity -cne "$container|inferencelab|ollama") {
        throw 'The Ollama container name belongs to an unrelated workload.'
    }
    $identity
}

if ([DateTimeOffset]::Now -ge $deadline) { throw 'Sprint deadline reached.' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Project virtual environment is missing.' }
if (@(Get-Process -Name 'Docker Desktop','com.docker.backend','vmmemWSL' -ErrorAction SilentlyContinue).Count) {
    throw 'This run requires a stopped Docker Desktop and WSL so it can safely own their lifecycle.'
}
if (Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue) { throw 'Ollama loopback port is occupied.' }
Add-Type -AssemblyName System.Windows.Forms
if ([Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -ne 'Online') { throw 'Ollama acceptance requires AC power.' }
$endpoint = Invoke-Native $docker @('context', 'inspect', 'desktop-linux', '--format', '{{.Endpoints.docker.Host}}') 5000
if ($endpoint -cne 'npipe:////./pipe/dockerDesktopLinuxEngine') { throw 'Docker Desktop Linux endpoint mismatch.' }

$null = [IO.Directory]::CreateDirectory($OutDir)
"Evidence: $OutDir"
$env:DOCKER_CONTEXT = 'desktop-linux'
$env:PYTHONPATH = Join-Path $root 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$gitHead = & git -C $root rev-parse HEAD
if ($LASTEXITCODE) { throw 'Git baseline could not be recorded.' }
& powercfg /GETACTIVESCHEME > (Join-Path $OutDir 'power.txt')
try {
    $monitorParams = @{
        FilePath = $pwsh
        ArgumentList = @('-NoProfile','-NonInteractive','-File',
            ('"' + (Join-Path $root 'scripts/monitor/Invoke-OllamaMonitor.ps1') + '"'), '-OutDir', ('"' + $monitorDir + '"'))
        WindowStyle = 'Hidden'; PassThru = $true
        RedirectStandardOutput = Join-Path $OutDir 'monitor.out'
        RedirectStandardError = Join-Path $OutDir 'monitor.err'
    }
    $monitor = Start-Process @monitorParams
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        $run = Read-Record (Join-Path $monitorDir 'run.json')
        if ($run) { break }
        if ($monitor.HasExited) { throw 'Ollama monitor could not initialize.' }
        Start-Sleep -Milliseconds 200
    } while ($timer.Elapsed.TotalSeconds -lt 10)
    if (-not $run -or $run.supervisor.pid -ne $monitor.Id) { throw 'Unexpected Ollama monitor run identity.' }
    $runId = $run.run_id
    "HOST_READY RAM=$(Wait-Admission) MiB"
    $ownedDesktop = $true
    $null = Invoke-Native $docker @('desktop', 'start', '--timeout', '120') 125000
    "DOCKER_IDLE RAM=$(Wait-Admission) MiB"
    @(
        Invoke-Native $docker @('version', '--format', '{{.Server.Version}}') 5000
        Invoke-Native $docker @('compose', 'version', '--short') 5000
        & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
    ) | Set-Content -LiteralPath (Join-Path $OutDir 'environment.txt') -Encoding utf8
    $running = Invoke-Native $docker @('ps', '--format', '{{.Names}}') 5000
    if ($running) { throw 'Docker reports existing running workloads. Ollama benchmark startup refused.' }
    $localImage = Invoke-Native $docker @('image', 'inspect', '--format', '{{.Os}}/{{.Architecture}}', $image) 8000
    if ($localImage -cne 'linux/amd64') { throw 'Pinned local Ollama image is unavailable for linux/amd64.' }
    $volume = Invoke-Native $docker @('volume', 'inspect', '--format', '{{.Name}}', 'inferencelab-ollama') 8000
    if ($volume -cne 'inferencelab-ollama') { throw 'The existing Ollama model volume is required.' }
    $null = Get-ProjectContainer
    $null = Assert-HostProbes
    $ownsContainer = $true
    $null = Invoke-Native $docker @('compose', '-f', $compose, 'up', '-d', '--no-deps', '--pull', 'never', '--no-build', 'ollama') 30000
    if (-not (Get-ProjectContainer)) { throw 'Ollama project container identity is unavailable after startup.' }
    $port = Invoke-Native $docker @('port', $container, '11434/tcp') 5000
    if ($port -cne '127.0.0.1:11434') { throw 'Ollama API is not bound exclusively to loopback.' }
    Set-Marker 'docker-ready'
    "OLLAMA_READY RAM=$(Wait-Admission -DockerReady) MiB"
    $null = Assert-HostProbes -DockerReady
    Set-Marker 'arm'
    $null = Wait-Admission -DockerReady -Armed
    & $python -B -m inferencelab.ollama_benchmark --out $results --monitor-dir $monitorDir --monitor-run-id $runId --git-head $gitHead --deadline ($Deadline.ToString('o')) --experiments $Experiments
    $exitCode = $LASTEXITCODE
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    $exitCode = 1
} finally {
    if ($monitor) {
        if ($ownsContainer) {
            $watch = [Diagnostics.Stopwatch]::StartNew()
            while ((Test-Path -LiteralPath (Join-Path $monitorDir 'tripped')) -and
                $watch.Elapsed.TotalSeconds -lt 80 -and -not $monitor.HasExited) {
                $events = Get-Content -LiteralPath (Join-Path $monitorDir 'events.jsonl') -Tail 10
                if ($events -match '"event":"(?:CONTAINER_STOP|DESKTOP_STOP|DESKTOP_STOP_ERROR)"') { break }
                Start-Sleep -Milliseconds 300
            }
            try {
                $running = Invoke-Native $docker @('ps', '--filter', "name=^/$container$", '--format', '{{.Names}}') 5000
                if ($running -ceq $container -and (Get-ProjectContainer)) {
                    try {
                        $null = Invoke-Native $docker @('exec', $container, 'ollama', 'stop', 'qwen3.5:0.8b-q8_0') 15000
                        'MODEL_UNLOAD_DONE'
                    } catch { [Console]::Error.WriteLine("Model unload: $($_.Exception.Message)") }
                    Set-Marker 'release'
                    $null = Invoke-Native $docker @('compose', '-f', $compose, 'stop', 'ollama') 60000
                    'OLLAMA_STOP_DONE'
                }
            } catch {
                [Console]::Error.WriteLine("Ollama cleanup: $($_.Exception.Message)")
                $exitCode = 1
            }
        }
        if ($ownedDesktop -and (Get-Process -Name 'Docker Desktop','com.docker.backend' -ErrorAction SilentlyContinue)) {
            try {
                $running = Invoke-Native $docker @('ps', '--format', '{{.Names}}') 5000
                if ($running) { throw 'Running containers exist; Desktop was left active.' }
                $null = Invoke-Native $docker @('desktop', 'stop', '--timeout', '45') 50000
                'DESKTOP_STOP_DONE'
            } catch {
                [Console]::Error.WriteLine("Docker Desktop cleanup: $($_.Exception.Message)")
                $exitCode = 1
            }
        }
        if (-not $monitor.HasExited) {
            Set-Marker 'finish'
            if (-not $monitor.WaitForExit(15000)) { $exitCode = 1; [Console]::Error.WriteLine('Monitor did not exit.') }
        }
    }
    (Get-Date -Format o) | Set-Content -LiteralPath (Join-Path $OutDir 'ended-local.txt') -Encoding utf8
}
if (Test-Path -LiteralPath $results) {
    & $python -B -m inferencelab.ollama_benchmark --out $results --report-only
    if ($LASTEXITCODE) { $exitCode = 1 }
}
exit $exitCode
