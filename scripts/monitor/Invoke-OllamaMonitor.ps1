#requires -Version 7.0
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutDir,
    [switch]$Sampler,
    [int]$SupervisorId
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..')).TrimEnd('\', '/')
$OutDir = [IO.Path]::GetFullPath($OutDir)
if ($OutDir.TrimEnd('\', '/') -eq $root -or $OutDir.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Monitor evidence must be outside the repository.'
}
for ($item = [IO.DirectoryInfo]::new($OutDir); $null -ne $item; $item = $item.Parent) {
    if ($item.Exists -and ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'Monitor evidence path cannot use a junction or symbolic link.'
    }
}
$null = [IO.Directory]::CreateDirectory($OutDir)
$compose = Join-Path $root 'deploy/ollama/compose.yaml'
$container = 'inferencelab-ollama'
$model = 'qwen3.5:0.8b-q8_0'
$docker = (Get-Command docker.exe -CommandType Application).Source
$gpu = 'C:\Windows\System32\nvidia-smi.exe'
$clockFrequency = [double][Diagnostics.Stopwatch]::Frequency
$startupLimits = @{ ram_min_mib = 3072; vram_max_exclusive_mib = 500; c_min_bytes = 30000000000 }
$runPath = Join-Path $OutDir 'run.json'
$run = $null

function Write-State([string]$Path, $Value) {
    $tmp = "$Path.tmp"
    [IO.File]::WriteAllText($tmp, (ConvertTo-Json $Value -Depth 8 -Compress))
    # Windows can briefly deny replacement while a reader holds the previous snapshot.
    for ($attempt = 0; ; $attempt++) {
        try {
            [IO.File]::Move($tmp, $Path, $true)
            break
        } catch [IO.IOException], [UnauthorizedAccessException] {
            if ($attempt -ge 7) { throw }
            Start-Sleep -Milliseconds 25
        }
    }
}

function Read-State([string]$Path) {
    if (-not [IO.File]::Exists($Path)) { return $null }
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    $reader = [IO.StreamReader]::new([IO.File]::Open($Path, 'Open', 'Read', $share))
    try { ConvertFrom-Json -InputObject $reader.ReadToEnd() -AsHashtable }
    finally { $reader.Dispose() }
}

function Add-Event([string]$Event, [string]$Detail) {
    $entry = @{ utc = [DateTime]::UtcNow.ToString('o'); event = $Event; detail = $Detail; pid = $PID; run_id = $run.run_id }
    Add-Content -LiteralPath (Join-Path $OutDir 'events.jsonl') -Value (ConvertTo-Json $entry -Compress)
}

function Invoke-MonitorNative([string]$File, [string[]]$Arguments, [int]$TimeoutMs) {
    $start = [Diagnostics.ProcessStartInfo]::new($File)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $start.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($start)
    try {
        $output = $process.StandardOutput.ReadToEndAsync()
        $errorOutput = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutMs)) {
            $process.Kill($true)
            throw "$([IO.Path]::GetFileName($File)) timed out after $TimeoutMs ms"
        }
        $stdout = $output.GetAwaiter().GetResult().Trim()
        $stderr = $errorOutput.GetAwaiter().GetResult().Trim()
        if ($process.ExitCode -ne 0) {
            throw "$([IO.Path]::GetFileName($File)) exit $($process.ExitCode): $stderr $stdout"
        }
        $stdout
    } finally {
        $process.Dispose()
    }
}

function Stop-GuardedRuntime([string]$Reason) {
    # Claim one shutdown so both processes can report a fault without racing stop commands.
    $claim = Join-Path $OutDir 'tripped'
    try { $latch = [IO.File]::Open($claim, 'CreateNew', 'Write', 'ReadWrite') }
    catch [IO.IOException] {
        if ([IO.File]::Exists($claim)) { return }
        throw
    }
    try {
        $writer = [IO.StreamWriter]::new($latch)
        $writer.WriteLine($Reason)
        $writer.Dispose()
    } finally {
        $latch.Dispose()
    }
    Add-Event 'PROTECTION_TRIP' $Reason

    try {
        $client = Read-State (Join-Path $OutDir 'active-client.json')
        if ($null -ne $client -and $client.run_id -ceq $run.run_id) {
            $candidate = Get-Process -Id $client.pid -ErrorAction SilentlyContinue
            if ($null -ne $candidate -and [math]::Abs($candidate.StartTime.ToUniversalTime().Ticks - $client.start_ticks) -le 10000) {
                Stop-Process -InputObject $candidate -Force
                Add-Event 'CLIENT_CANCELLED' "pid=$($client.pid)"
            }
        }
    } catch { Add-Event 'CANCEL_ERROR' $_.Exception.Message }

    try {
        $result = Invoke-MonitorNative $docker @('exec', $container, 'ollama', 'stop', $model) 15000
        Add-Event 'UNLOAD' $result
    } catch { Add-Event 'UNLOAD_ERROR' $_.Exception.Message }

    try {
        $result = Invoke-MonitorNative $docker @('compose', '-f', $compose, 'stop', 'ollama') 60000
        Add-Event 'CONTAINER_STOP' $result
    } catch {
        Add-Event 'CONTAINER_STOP_ERROR' $_.Exception.Message
        try {
            $running = Invoke-MonitorNative $docker @('ps', '--format', '{{.Names}}') 5000
            $others = @($running -split '\r?\n' | Where-Object { $_ -and $_ -ne $container })
            if ($others.Count -gt 0) {
                Add-Event 'DESKTOP_STOP_SKIPPED' 'Other Docker workloads are running.'
            } else {
                $result = Invoke-MonitorNative $docker @('desktop', 'stop') 45000
                Add-Event 'DESKTOP_STOP' $result
            }
        } catch { Add-Event 'DESKTOP_STOP_ERROR' $_.Exception.Message }
    }
}

$probes = [ordered]@{
    gpu = @{
        interval = 500; max_age = 2.5
        probe = {
            $raw = Invoke-MonitorNative $gpu @('--query-gpu=index,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits') 1800
            if ($raw -notmatch '^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*$') { throw "Unexpected GPU fields: $raw" }
            $result = @{ index = [int]$Matches[1]; used_mib = [int]$Matches[2]; total_mib = [int]$Matches[3]; utilization = [int]$Matches[4]; raw = $raw }
            if ($result.total_mib -le 0 -or $result.used_mib -gt $result.total_mib -or $result.utilization -gt 100) { throw "Invalid GPU values: $raw" }
            $result
        }
    }
    ram = @{
        interval = 850; max_age = 3
        probe = {
            $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -OperationTimeoutSec 2
            if ($null -eq $mem.AvailableMBytes) { throw 'CIM AvailableMBytes is missing.' }
            @{ available_mib = [long]$mem.AvailableMBytes }
        }
    }
    paging = @{
        interval = 1000; max_age = 3
        probe = {
            $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -OperationTimeoutSec 2
            if ($null -eq $mem.PagesPersec -or $null -eq $mem.PagesOutputPersec) { throw 'CIM paging counters are missing.' }
            @{ pages_per_sec = [long]$mem.PagesPersec; pages_output_per_sec = [long]$mem.PagesOutputPersec }
        }
    }
    disk = @{
        interval = 1000; max_age = 3
        probe = {
            $volumes = @(Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='C:' OR DeviceID='D:'" -OperationTimeoutSec 2)
            $bytes = @{}
            foreach ($volume in $volumes) { $bytes[$volume.DeviceID] = $volume.FreeSpace }
            if ($null -eq $bytes['C:'] -or $null -eq $bytes['D:']) { throw 'CIM free space for C: or D: is missing.' }
            @{ c_free_bytes = [long]$bytes['C:']; d_free_bytes = [long]$bytes['D:'] }
        }
    }
    docker = @{
        interval = 1000; max_age = 6
        probe = {
            if (-not [IO.File]::Exists((Join-Path $OutDir 'docker-ready'))) { throw 'Docker sampling is waiting for preflight.' }
            $state = Invoke-MonitorNative $docker @('inspect', '--format', '{{.State.Running}} {{.State.OOMKilled}}', $container) 1600
            if ($state -match 'true$') { throw "Docker reports OOMKilled: $state" }
            if ($state -cne 'true false') { throw "Project container is not running: $state" }
            $raw = Invoke-MonitorNative $docker @('stats', '--no-stream', '--format', '{{json .}}', $container) 3800
            $stats = ConvertFrom-Json $raw -AsHashtable
            if ($stats.Name -ne $container -or -not $stats.MemUsage -or $stats.MemUsage -eq '0B / 0B') { throw "Invalid Docker stats: $raw" }
            @{ state = $state; stats = $stats; raw = $raw }
        }
    }
}

function Start-Sampling {
    $nativeCode = (Get-Command Invoke-MonitorNative).Definition
    $writeCode = (Get-Command Write-State).Definition
    foreach ($name in $probes.Keys) {
        $config = $probes[$name]
        Start-ThreadJob -Name $name -ThrottleLimit $probes.Count -ScriptBlock {
            param($Name, $Interval, $ProbeCode, $OutDir, $docker, $container, $gpu, $NativeCode, $WriteCode, $RunId)
            Set-StrictMode -Version Latest
            $ErrorActionPreference = 'Stop'
            Set-Item Function:Invoke-MonitorNative ([scriptblock]::Create($NativeCode))
            Set-Item Function:Write-State ([scriptblock]::Create($WriteCode))
            $probe = [scriptblock]::Create($ProbeCode)
            $latest = Join-Path $OutDir "$Name.latest.json"
            $log = Join-Path $OutDir "$Name.jsonl"
            $consecutive = 0
            while (-not [IO.File]::Exists((Join-Path $OutDir 'finish'))) {
                $timer = [Diagnostics.Stopwatch]::StartNew()
                $entry = @{ utc = [DateTime]::UtcNow.ToString('o'); tick = [Diagnostics.Stopwatch]::GetTimestamp(); run_id = $RunId }
                try {
                    $entry.value = & $probe
                    $entry.ok = $true
                    $consecutive++
                } catch {
                    $entry.ok = $false
                    $entry.error = $_.Exception.Message
                    $consecutive = 0
                }
                $entry.consecutive = $consecutive
                Add-Content -LiteralPath $log -Value (ConvertTo-Json $entry -Depth 8 -Compress)
                Write-State $latest $entry
                $remaining = $Interval - $timer.ElapsedMilliseconds
                if ($remaining -gt 0) { Start-Sleep -Milliseconds $remaining }
            }
        } -ArgumentList $name, $config.interval, $config.probe.ToString(), $OutDir, $docker, $container, $gpu, $nativeCode, $writeCode, $run.run_id
    }
}

if ($Sampler) {
    $run = Read-State $runPath
    $supervisor = Get-Process -Id $SupervisorId
    if ($run.supervisor.pid -ne $SupervisorId -or $run.supervisor.start_ticks -ne $supervisor.StartTime.ToUniversalTime().Ticks) {
        throw 'Ollama sampler supervisor identity mismatch.'
    }
    $jobs = @(Start-Sampling)
    while (-not [IO.File]::Exists((Join-Path $OutDir 'finish'))) {
        if ($supervisor.HasExited) {
            if ([IO.File]::Exists((Join-Path $OutDir 'arm')) -and
                -not [IO.File]::Exists((Join-Path $OutDir 'release'))) {
                Stop-GuardedRuntime 'supervisor exited'
            }
            break
        }
        if (@($jobs | Where-Object State -in 'Failed', 'Stopped', 'Completed').Count -gt 0) {
            foreach ($job in $jobs | Where-Object State -in 'Failed', 'Stopped', 'Completed') {
                Add-Event 'SAMPLER_JOB_EXIT' "$($job.Name) $($job.State): $($job.JobStateInfo.Reason)"
            }
            exit 1
        }
        Start-Sleep -Milliseconds 200
    }
    exit 0
}

$owner = [IO.File]::Open((Join-Path $OutDir 'supervisor.lock'), 'CreateNew', 'Write', 'Read')
$run = @{
    run_id = [guid]::NewGuid().ToString('N'); profile = 'ollama'
    supervisor = @{ pid = $PID; start_ticks = (Get-Process -Id $PID).StartTime.ToUniversalTime().Ticks }
}
Write-State $runPath $run
$pwsh = (Get-Process -Id $PID).Path
$start = [Diagnostics.ProcessStartInfo]::new($pwsh)
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
foreach ($argument in @('-NoProfile', '-NonInteractive', '-File', $PSCommandPath, '-OutDir', $OutDir, '-Sampler', '-SupervisorId', "$PID")) {
    $start.ArgumentList.Add($argument)
}
$samplerProcess = [Diagnostics.Process]::Start($start)
$samplerIdentity = @{ pid = $samplerProcess.Id; start_ticks = $samplerProcess.StartTime.ToUniversalTime().Ticks }
$ramWindow = [Collections.Generic.Queue[object]]::new()
$lowSince = $null
$pagingSince = $null
$lastRamTick = 0
$admitted = $false
$seq = 0L
try {
    Add-Event 'MONITOR_START' "sampler_pid=$($samplerProcess.Id)"
    while (-not [IO.File]::Exists((Join-Path $OutDir 'finish'))) {
        $now = [Diagnostics.Stopwatch]::GetTimestamp()
        $armed = [IO.File]::Exists((Join-Path $OutDir 'arm')) -and -not [IO.File]::Exists((Join-Path $OutDir 'release'))
        $samples = @{}
        $faults = [Collections.Generic.List[string]]::new()
        if ($samplerProcess.HasExited) { $faults.Add('sampler process exited') }
        foreach ($name in $probes.Keys) {
            $sample = Read-State (Join-Path $OutDir "$name.latest.json")
            $samples[$name] = $sample
            if ($null -eq $sample -or $sample.run_id -cne $run.run_id) { $faults.Add("$name sample missing or from another run") }
            elseif (($now - $sample.tick) / $clockFrequency -gt $probes[$name].max_age) { $faults.Add("$name sample expired") }
            elseif (-not $sample.ok) { $faults.Add("$name failed: $($sample.error)") }
        }
        $healthy = $faults.Count -eq 0
        $ready = $false
        if ($healthy) {
            $ram = $samples.ram.value.available_mib
            $ready = @($samples.Values | Where-Object consecutive -lt 3).Count -eq 0 -and
                $ram -ge $startupLimits.ram_min_mib -and $samples.gpu.value.used_mib -lt $startupLimits.vram_max_exclusive_mib -and
                $samples.disk.value.c_free_bytes -ge $startupLimits.c_min_bytes
            if ($armed -and -not $admitted -and -not $ready) { $faults.Add('startup resource thresholds or consecutive samples not satisfied') }
            if ($armed -and $admitted) {
                while ($ramWindow.Count -gt 0 -and ($now - $ramWindow.Peek().tick) / $clockFrequency -gt 5) { $null = $ramWindow.Dequeue() }
                if ($samples.ram.tick -ne $lastRamTick) {
                    $lastRamTick = $samples.ram.tick
                    if ($ram -lt 1024 -and @($ramWindow.ToArray() | Where-Object { $_.mib - $ram -ge 1024 }).Count -gt 0) {
                        $faults.Add('available RAM fell by at least 1 GiB in 5 s and is now below 1 GiB')
                    }
                    $ramWindow.Enqueue(@{ tick = $lastRamTick; mib = $ram })
                }
                if ($ram -ge 1024) { $lowSince = $null }
                elseif ($null -eq $lowSince) { $lowSince = $samples.ram.tick }
                elseif (($now - $lowSince) / $clockFrequency -ge 30) { $faults.Add('available RAM below 1 GiB for 30 s') }
                if ($samples.paging.value.pages_output_per_sec -lt 1024) { $pagingSince = $null }
                elseif ($null -eq $pagingSince) { $pagingSince = $samples.paging.tick }
                elseif (($now - $pagingSince) / $clockFrequency -ge 5) { $faults.Add('sustained paging: at least 1024 pages output/s for 5 s') }
            }
        }
        if ($armed -and [IO.File]::Exists((Join-Path $OutDir 'stop-request'))) {
            $faults.Add('operator or smoke requested stop: ' + (Get-Content -Raw -LiteralPath (Join-Path $OutDir 'stop-request')).Trim())
        }
        if ($armed -and $faults.Count -eq 0 -and -not $admitted) {
            $admitted = $true
            $lastRamTick = $samples.ram.tick
            $ramWindow.Enqueue(@{ tick = $lastRamTick; mib = $samples.ram.value.available_mib })
            Add-Event 'ARMED' 'All five probes produced at least three consecutive valid samples and startup thresholds passed.'
        }
        $tripped = [IO.File]::Exists((Join-Path $OutDir 'tripped'))
        $permitted = $armed -and $admitted -and $faults.Count -eq 0 -and -not $tripped
        $seq++
        Write-State (Join-Path $OutDir 'status.json') @{
            schema = 'inferencelab.monitor.status/v2'; profile = 'ollama'; run_id = $run.run_id
            seq = $seq; unix_ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
            supervisor = $run.supervisor; sampler = $samplerIdentity
            phase = $(if ($permitted) { 'INFERENCE' } elseif ($tripped) { 'TRIPPED' } else { 'PREFLIGHT' })
            tripped = $tripped; inference_permit = $permitted
            utc = [DateTime]::UtcNow.ToString('o'); tick = $now; supervisor_pid = $PID; sampler_pid = $samplerProcess.Id
            healthy = $healthy; ready = $ready; permit = $permitted
            faults = $faults.ToArray(); samples = $samples; startup_limits = $startupLimits
            startup_sample_max_age_sec = @{ ram = $probes.ram.max_age; gpu = $probes.gpu.max_age; disk = $probes.disk.max_age }
        }
        if ($armed -and $faults.Count -gt 0 -and -not $tripped) { Stop-GuardedRuntime ($faults -join '; ') }
        Start-Sleep -Milliseconds 200
    }
} catch {
    if ([IO.File]::Exists((Join-Path $OutDir 'arm')) -and
        -not [IO.File]::Exists((Join-Path $OutDir 'release'))) { Stop-GuardedRuntime "supervisor error: $($_.Exception.Message)" }
    throw
} finally {
    [IO.File]::WriteAllText((Join-Path $OutDir 'finish'), '')
    if (-not $samplerProcess.WaitForExit(6500)) { $samplerProcess.Kill($true) }
    $samplerProcess.Dispose()
    $owner.Dispose()
    Add-Event 'MONITOR_END' 'Sampler has exited.'
}
