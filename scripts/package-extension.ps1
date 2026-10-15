$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem
$workspacePath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$artifactPath = Join-Path $workspacePath 'artifacts'
[System.IO.Directory]::CreateDirectory($artifactPath) | Out-Null
$version = (Get-Content -LiteralPath (Join-Path $workspacePath 'manifest.json') -Raw | ConvertFrom-Json).version
$stamp = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')
$zipPath = Join-Path $artifactPath "spotifixer-$version-$stamp.zip"
$files = @('manifest.json','background.js','content.js','popup.html','popup.js','icon128.png',
    'playback-clock.js','sync-client.js','sync-background.js','sync-offscreen.html','sync-offscreen.js','sync-pcm-worklet.js')
$stream = [System.IO.File]::Open($zipPath,[System.IO.FileMode]::CreateNew)
$archive = [System.IO.Compression.ZipArchive]::new($stream,[System.IO.Compression.ZipArchiveMode]::Create)
$receipts = @()
try {
    foreach ($entry in $files) {
        $source = Join-Path $workspacePath $entry
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive,$source,$entry,[System.IO.Compression.CompressionLevel]::Optimal) | Out-Null
        $receipts += @{ path = $entry; sha256 = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant() }
    }
} finally { $archive.Dispose(); $stream.Dispose() }
@{ version = $version; createdUtc = [DateTime]::UtcNow.ToString('o'); files = $receipts;
   zipSha256 = (Get-FileHash -LiteralPath $zipPath -Algorithm SHA256).Hash.ToLowerInvariant() } |
    ConvertTo-Json -Depth 5 | Set-Content -LiteralPath ($zipPath + '.json')
Get-Item -LiteralPath $zipPath | Select-Object FullName,Length
