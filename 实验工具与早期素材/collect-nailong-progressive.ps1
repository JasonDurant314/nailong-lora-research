$ErrorActionPreference = 'Stop'
$curriculumKey = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.ssh/codex_autodl_rsi'
$curriculumOptions = @('-i', $curriculumKey, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
    '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3')
$curriculumHost = 'root@connect.nmb1.seetacloud.com'
$curriculumRemote = '/root/autodl-tmp/nailong-progressive'
$curriculumLocal = (Resolve-Path -LiteralPath 'output/nailong-sd15-pilot/progressive').Path
$stateCommand = 'cd /root/autodl-tmp/nailong-progressive && cat stage && if test -f results.sha256; then cat results.sha256; fi'
$failures = 0
while ($true) {
    $status = ssh @curriculumOptions -p 37826 $curriculumHost $stateCommand
    if ($LASTEXITCODE -ne 0) {
        $failures++
        if ($failures -ge 3) { throw 'Three consecutive connection failures.' }
    }
    else {
        $failures = 0
        $statusText = $status -join ' '
        Write-Output "$(Get-Date -Format 'HH:mm:ss') $statusText"
        if ($statusText -match 'failed:') { throw 'Remote experiment failed. Inspect job.log.' }
        if ($statusText -match '([0-9a-f]{64})\s+results.tar.gz') {
            $expectedHash = $Matches[1]
            break
        }
    }
    Start-Sleep -Seconds 45
}

$batch = Join-Path $curriculumLocal 'sftp-batch.txt'
Set-Content -LiteralPath $batch -Encoding ascii -Value "reget $curriculumRemote/results.tar.gz results.tar.gz.part"
Push-Location -LiteralPath $curriculumLocal
try {
    for ($attempt = 1; $attempt -le 8; $attempt++) {
        sftp @curriculumOptions -P 37826 -B 65536 -R 32 -b $batch $curriculumHost
        if ($LASTEXITCODE -eq 0) { break }
        Write-Output "Resuming archive download, attempt $attempt."
    }
    if ((Get-FileHash -LiteralPath 'results.tar.gz.part').Hash -ne $expectedHash) { throw 'Archive hash mismatch.' }
    Move-Item -LiteralPath 'results.tar.gz.part' -Destination 'results.tar.gz'
    Remove-Item -LiteralPath $batch
    Write-Output "Verified local archive $expectedHash"
}
finally { Pop-Location }

ssh @curriculumOptions -p 37826 $curriculumHost 'sync && /usr/bin/shutdown'
Write-Output "Shutdown command SSH exit code $LASTEXITCODE"
Start-Sleep -Seconds 8
$reply = ssh @curriculumOptions -p 37826 $curriculumHost 'printf running' 2>&1
Write-Output "Shutdown verification SSH exit $LASTEXITCODE. $reply"
