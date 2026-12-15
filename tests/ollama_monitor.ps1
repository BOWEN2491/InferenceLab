#requires -Version 7.0
$ErrorActionPreference='Stop'
$repo = Split-Path $PSScriptRoot -Parent
. (Join-Path $repo 'scripts/lib/Common.ps1')
$base = $env:INFERENCELAB_TEST_EVIDENCE
if (-not $base) { $base = [IO.Path]::GetTempPath() }
$root = Assert-EvidencePath (Join-Path $base ([guid]::NewGuid().ToString('N'))) $repo
$null = [IO.Directory]::CreateDirectory($root)
$fixture = Join-Path $root 'FixtureMonitor.ps1'
$s = [IO.File]::ReadAllText((Join-Path $repo 'scripts/monitor/Invoke-OllamaMonitor.ps1')).Replace("`r`n", "`n")
$binding = '$root = ''' + $repo.Replace("'", "''") + ''''
$s = $s -replace '(?m)^\$root = \[IO\.Path\]::GetFullPath\(.+$', $binding.Replace('$', '$$')
if (-not $s.Contains($binding)) { throw 'Fixture repository root replacement failed' }
$s = $s.Replace('    $start = [Diagnostics.ProcessStartInfo]::new($File)', @'
    if ($Arguments[0] -in 'exec', 'compose') { return "SIMULATED $($Arguments -join ' ')" }
    throw "Fixture has no native runtime access: $($Arguments -join ' ')"
'@)
$gpu = @'
            if ([IO.File]::Exists((Join-Path $OutDir 'fault-gpu'))) { throw 'simulated GPU command failure' }
            if ([IO.File]::Exists((Join-Path $OutDir 'stall-gpu'))) { Start-Sleep -Seconds 9 }
            return @{ index = 0; used_mib = 10; total_mib = 8188; utilization = 0; raw = 'fixture' }
'@
$s = $s.Replace('            $raw = Invoke-MonitorNative $gpu', $gpu + [char]10 + '            $raw = Invoke-MonitorNative $gpu')
$anchor = '            if (-not [IO.File]::Exists((Join-Path $OutDir ''docker-ready'')))'
$s = $s.Replace($anchor, '            return @{ state = ''true false''; stats = @{ Name = ''inferencelab-ollama''; MemUsage = ''320MiB / 7GiB'' }; raw = ''fixture'' }' + [char]10 + $anchor)
$anchor = '    ram = @{' + [char]10 + '        interval = 850; max_age = 3' + [char]10 + '        probe = {'
$s = $s.Replace($anchor, $anchor + [char]10 + '            return @{ available_mib = 6000 }')
if ($s -notmatch 'simulated GPU command failure' -or $s -notmatch 'available_mib = 6000' -or $s -notmatch '320MiB / 7GiB') { throw 'Fixture extraction failed' }
$s = $s.Replace('$docker = (Get-Command docker.exe -CommandType Application).Source', '$docker = "fixture"')
$s = $s.Replace('            $volumes = @(', '            return @{ c_free_bytes = 40000000000; d_free_bytes = 40000000000 }' + [char]10 + '            $volumes = @(')
$s = $s.Replace('            $mem = Get-CimInstance', '            return @{ pages_output_per_sec = 0; pages_per_sec = 0 }' + [char]10 + '            $mem = Get-CimInstance')
if ($s.Contains('Get-Command docker.exe') -or $s.Contains('::new($File)') -or -not $s.Contains('SIMULATED')) { throw 'Native isolation failed' }
[IO.File]::WriteAllText($fixture, $s)

function Start-Child([string]$Exe, [string[]]$Arguments, [string]$Name) {
    $quoted = foreach ($arg in $Arguments) { '"' + $arg + '"' }
    Start-Process -FilePath $Exe -ArgumentList $quoted -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $root "$Name.out") -RedirectStandardError (Join-Path $root "$Name.err")
}
function Until([scriptblock]$Condition, [string]$Failure, [int]$Seconds=15) {
    $timer=[Diagnostics.Stopwatch]::StartNew()
    do {
        if (& $Condition) { return }
        Start-Sleep -Milliseconds 125
    } while ($timer.Elapsed.TotalSeconds -lt $Seconds)
    throw $Failure
}
function State([string]$Directory) {
    $path=Join-Path $Directory 'status.json'
    if (-not (Test-Path -LiteralPath $path)) { return @{} }
    try { Get-Content -Raw -LiteralPath $path | ConvertFrom-Json -AsHashtable } catch { @{} }
}
function Mark([string]$Directory, [string]$Name) { [IO.File]::WriteAllText((Join-Path $Directory $Name), '') }

$pwsh=(Get-Process -Id $PID).Path
$python = $env:INFERENCELAB_PYTHON
if (-not $python) { $python = Join-Path $repo '.venv/Scripts/python.exe' }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python missing at $python. Set INFERENCELAB_PYTHON to the project venv python.exe."
}
$mock = Join-Path $PSScriptRoot 'ollama_mock.py'
$server = Start-Child $python @('-B',$mock,$root) 'mock'
$blocked = $null
try {
    Until { Test-Path -LiteralPath (Join-Path $root 'fixture-port') } 'Fixture server did not start'
    $port = [int](Get-Content -LiteralPath (Join-Path $root 'fixture-port'))
    & $python -B $mock $root $port (Join-Path $root 'no-permit') *> (Join-Path $root 'no-permit.txt')
    if ($LASTEXITCODE -ne 42 -or (Test-Path (Join-Path $root 'request-arrived'))) { throw 'An unguarded generation was not rejected' }
    'PASS generation without a monitor rejected before POST'
    foreach ($case in @('probe-error-and-blocked-request','expired-sample','sampler-exit','supervisor-exit')) {
        $dir = Join-Path $root $case
        $null = [IO.Directory]::CreateDirectory($dir)
        $monitor = Start-Child $pwsh @('-NoProfile','-NonInteractive','-File',$fixture,'-OutDir',$dir) $case
        try {
            Until { (State $dir).ready } "$case monitor never became ready"
            $baseline = State $dir
            if ($baseline.samples.Count -ne 5 -or @($baseline.samples.Values | Where-Object consecutive -lt 3).Count -ne 0) { throw "$case missing consecutive successful probes" }
            Mark $dir 'arm'
            Until { (State $dir).permit } "$case was not armed"
            $live = State $dir
            switch ($case) {
                'probe-error-and-blocked-request' {
                    $blocked = Start-Child $python @('-B',$mock,$root,$port,$dir,$live.run_id) 'blocked-http'
                    Until { Test-Path -LiteralPath (Join-Path $root 'request-arrived') } 'No guarded request reached the blocking mock'
                    Mark $dir 'fault-gpu'
                }
                'expired-sample' { Mark $dir 'stall-gpu' }
                'sampler-exit' { Stop-Process -Id $live.sampler_pid -Force }
                'supervisor-exit' { Stop-Process -InputObject $monitor -Force }
            }
            $eventsPath = Join-Path $dir 'events.jsonl'
            Until { (Get-Content -Raw -LiteralPath $eventsPath) -match 'CONTAINER_STOP' } "$case never entered simulated stop"
            $events = @(Get-Content -LiteralPath $eventsPath | ForEach-Object { ConvertFrom-Json $_ })
            $trip = $events | Where-Object event -eq 'PROTECTION_TRIP'
            if (-not $trip -or -not ($events | Where-Object event -eq 'UNLOAD')) { throw "$case is missing trip or unload event" }
            $expected = switch ($case) {
                'probe-error-and-blocked-request' { 'gpu failed: simulated GPU command failure' }
                'expired-sample' { 'gpu sample expired' }
                'sampler-exit' { 'sampler process exited' }
                'supervisor-exit' { 'supervisor exited' }
            }
            if (-not $trip.detail.Contains($expected)) { throw "$case unexpected fault: $($trip.detail)" }
            if ($case -ne 'supervisor-exit' -and (State $dir).permit) { throw "$case still permits a new request" }
            if ($case -eq 'probe-error-and-blocked-request') {
                Until { $blocked.HasExited } 'Blocked client was not cancelled'
                if (-not ($events | Where-Object event -eq 'CLIENT_CANCELLED')) { throw 'Missing cancellation evidence' }
                Until { (State $dir).samples.ram.tick -gt $live.samples.ram.tick } 'RAM did not continue sampling after GPU error'
                $after = State $dir
                foreach ($name in @('ram','paging','disk','docker')) {
                    if (-not $after.samples[$name].ok) { throw "GPU error affected the $name probe" }
                }
            }
            "PASS $case $($trip.detail)"
        } finally {
            Mark $dir 'finish'
            if (-not $monitor.WaitForExit(10000)) { Stop-Process -InputObject $monitor -Force }
        }
    }
} finally {
    if ($null -ne $blocked -and -not $blocked.HasExited) { Stop-Process -InputObject $blocked -Force }
    if (-not $server.HasExited) { Stop-Process -InputObject $server -Force }
}
