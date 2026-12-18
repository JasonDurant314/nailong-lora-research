$ErrorActionPreference = 'Stop'
$formalKey = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.ssh/codex_autodl_rsi'
$formalSsh = @('-i', $formalKey, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
    '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3')
$formalHost = 'root@connect.nmb1.seetacloud.com'
$formalRemote = '/root/autodl-tmp/nailong-sd15-pilot/formal-20261204'
$formalRoot = (Resolve-Path -LiteralPath 'output/nailong-sd15-pilot/formal').Path
$bundle = 'formal-results.tar.gz'
$partial = "$bundle.part"
$expectedSize = 484465421
$expectedHash = '98b3a71cd3c882ab76cb5e32043362f2806bf2b1659a6de607c70488e41fb944'

Push-Location -LiteralPath $formalRoot
try {
    if (!(Test-Path -LiteralPath $bundle)) {
        $batch = Join-Path $formalRoot 'sftp-resume.txt'
        Set-Content -LiteralPath $batch -Encoding ascii -Value "reget $formalRemote/$bundle $partial"
        $previous = 0
        $stalls = 0
        for ($attempt = 1; $attempt -le 24; $attempt++) {
            sftp @formalSsh -P 30297 -B 65536 -R 32 -b $batch $formalHost
            $size = (Get-Item -LiteralPath $partial).Length
            Write-Output "Transferred $size / $expectedSize bytes."
            if ($size -eq $expectedSize) { break }
            if ($size -le $previous) { $stalls++ } else { $stalls = 0 }
            if ($size -gt $expectedSize -or $stalls -ge 3) { throw 'Resumed download is stalled or invalid.' }
            $previous = $size
        }
        if ((Get-Item -LiteralPath $partial).Length -ne $expectedSize) { throw 'Incomplete archive.' }
        if ((Get-FileHash -LiteralPath $partial).Hash -ne $expectedHash) { throw 'Archive SHA-256 mismatch.' }
        Move-Item -LiteralPath $partial -Destination $bundle
        Remove-Item -LiteralPath $batch
    }
    elseif ((Get-FileHash -LiteralPath $bundle).Hash -ne $expectedHash) { throw 'Archive SHA-256 mismatch.' }
    Write-Output 'Local archive verified before shutdown.'
}
finally {
    Pop-Location
}

ssh @formalSsh -p 30297 $formalHost 'cd /root/autodl-tmp/nailong-sd15-pilot/formal-20261204 && grep -qx complete results/stage && sync && /usr/bin/shutdown'
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 255) { exit $LASTEXITCODE }
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    Start-Sleep -Seconds 5
    $reply = ssh @formalSsh -p 30297 $formalHost 'printf running' 2>&1
    if ($LASTEXITCODE -eq 255 -and "$reply" -match 'Connection refused|Connection timed out') {
        Write-Output "Post-shutdown SSH check: $reply"
        exit 0
    }
}
throw 'The SSH endpoint did not confirm that the instance shut down.'
