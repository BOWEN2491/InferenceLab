function Assert-EvidencePath([string]$Path, [string]$RepoRoot) {
    if (-not $Path) { throw 'MonitorDir is required.' }
    $full = [IO.Path]::GetFullPath($Path)
    if ($full.TrimEnd('\', '/') -eq $RepoRoot -or $full.StartsWith($RepoRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Monitor evidence must be outside the repository.'
    }
    Assert-NoReparsePath $full
    $full
}

function Assert-NoReparsePath([string]$Path) {
    $itemPath = [IO.Path]::GetFullPath($Path)
    while ($itemPath) {
        try {
            if ([IO.File]::GetAttributes($itemPath) -band [IO.FileAttributes]::ReparsePoint) {
                throw 'Monitor paths cannot use a junction or symbolic link.'
            }
        } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] { }
        $itemPath = [IO.Path]::GetDirectoryName($itemPath)
    }
}

function Read-Record([string]$Path) {
    Assert-NoReparsePath $Path
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    try { $stream = [IO.File]::Open($Path, 'Open', 'Read', $share) }
    catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] { return $null }
    $reader = [IO.StreamReader]::new($stream)
    try {
        $jsonOptions = @{}
        if ((Get-Command ConvertFrom-Json).Parameters.ContainsKey('DateKind')) { $jsonOptions.DateKind = 'String' }
        ConvertFrom-Json -InputObject $reader.ReadToEnd() -AsHashtable @jsonOptions -ErrorAction Stop
    }
    finally { $reader.Dispose() }
}

function New-NativeStart([string]$Executable, [string[]]$Arguments) {
    $start = [Diagnostics.ProcessStartInfo]::new($Executable)
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    foreach ($argument in $Arguments) { $start.ArgumentList.Add($argument) }
    $start
}

function Invoke-Native([string[]]$Command, [string[]]$Arguments, [int]$TimeoutMs) {
    $prefix = @()
    if ($Command.Count -gt 1) { $prefix = $Command[1..($Command.Count - 1)] }
    $start = New-NativeStart $Command[0] ($prefix + $Arguments)
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($start)
    try {
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit($TimeoutMs)) {
            try { $process.Kill($true) } catch [InvalidOperationException] { }
            throw "$($Arguments[0]) timed out after $TimeoutMs ms"
        }
        if (-not [Threading.Tasks.Task]::WaitAll([Threading.Tasks.Task[]]@($stdout, $stderr), 500)) { throw "$($Arguments[0]) output did not close" }
        if ($process.ExitCode -ne 0) {
            throw "$($Arguments[0]) exit $($process.ExitCode): $($stderr.Result.Trim()) $($stdout.Result.Trim())"
        }
        $stdout.Result.Trim()
    } finally { $process.Dispose() }
}

function Get-LiveProcess([int]$ProcessId, [long]$StartTicks, [long]$Tolerance = 0) {
    $candidate = Get-Process -Id $ProcessId -ErrorAction SilentlyContinue
    if ($null -ne $candidate) {
        try {
            # Pin the native process handle before matching identity or attempting cancellation.
            $null = $candidate.Handle
            if (-not $candidate.HasExited -and [Math]::Abs($candidate.StartTime.ToUniversalTime().Ticks - $StartTicks) -le $Tolerance) {
                return $candidate
            }
        } catch [InvalidOperationException], [ComponentModel.Win32Exception] { }
        $candidate.Dispose()
    }
}
