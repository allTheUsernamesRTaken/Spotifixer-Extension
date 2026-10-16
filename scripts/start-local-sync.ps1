[CmdletBinding()]
param(
    [switch]$CacheOnly,
    [switch]$AcousticOutliers,
    [switch]$UseContainer,
    [ValidateRange(1,65535)][int]$Port = 43128,
    [double]$Deadline = 0
)
$ErrorActionPreference = 'Stop'
$workspacePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$pythonPath = Join-Path $workspacePath 'experiments/lyrics-alignment/.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath -PathType Leaf)) {
    $pythonPath = (Get-Command python -ErrorAction Stop).Source
}
if ($Deadline -gt 0 -and $Deadline -le [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()) {
    throw 'The supplied work deadline has expired.'
}
$helperArguments = @('-m','local_sync.server','--port',[string]$Port)
if ($CacheOnly) {
    $helperArguments = @('-S') + $helperArguments + @('--cache-only')
} elseif (-not $UseContainer) {
    $runtimePath = Join-Path $workspacePath 'local_sync/.state/cpu-runtime-v2'
    $archivePath = Join-Path $workspacePath 'local_sync/.state/lexicon-archive-v1'
    $ffmpegPath = Join-Path $workspacePath 'experiments/lyrics-alignment/.tools/ffmpeg/ffmpeg.exe'
    foreach ($neededPath in @((Join-Path $runtimePath 'runtime.json'),(Join-Path $archivePath 'archive.json'),$ffmpegPath)) {
        if (-not (Test-Path -LiteralPath $neededPath -PathType Leaf)) {
            throw "Prepare the local runtime/archive/FFmpeg first: $neededPath. See local_sync/README.md."
        }
    }
    $helperArguments = @('-S') + $helperArguments + @('--runtime',$runtimePath,'--archive',$archivePath,'--ffmpeg',$ffmpegPath)
}
if ($AcousticOutliers -and -not $CacheOnly) { $helperArguments += '--acoustic-outliers' }
if ($Deadline -gt 0) { $helperArguments += @('--deadline',[string]$Deadline) }
Push-Location -LiteralPath $workspacePath
try {
    & $pythonPath @helperArguments
    if ($LASTEXITCODE -ne 0) { throw "Local helper exited with code $LASTEXITCODE" }
} finally { Pop-Location }
