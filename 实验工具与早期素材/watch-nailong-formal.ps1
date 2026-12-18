$ErrorActionPreference = 'Stop'
$formalKey = Join-Path ([Environment]::GetFolderPath('UserProfile')) '.ssh/codex_autodl_rsi'
$formalSsh = @('-i', $formalKey, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
    '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3')
$formalHost = 'root@connect.nmb1.seetacloud.com'
$formalRemote = '/root/autodl-tmp/nailong-sd15-pilot/formal-20261204'
$formalLocal = (Resolve-Path -LiteralPath 'output/nailong-sd15-pilot/formal').Path

$watch = @'
set -eu
cd /root/autodl-tmp/nailong-sd15-pilot/formal-20261204
exec 9>collection.lock
flock -n 9
job=$(cat job.pid)
previous=''
ticks=0
while :; do
    stage=$(cat results/stage 2>/dev/null || printf setup)
    if [ "$stage" != "$previous" ] || [ "$ticks" -ge 8 ]; then
        printf '%s %s\n' "$(date -Is)" "$stage" >&2
        previous=$stage
        ticks=0
    fi
    case "$stage" in
        complete) break ;;
        failed:*) tail -n 25 job.log >&2; exit 1 ;;
    esac
    state=$(ps -p "$job" -o stat=)
    case "$state" in
        Z*|'') tail -n 25 job.log >&2; exit 1 ;;
    esac
    ticks=$((ticks + 1))
    sleep 8
done
test "$(find results/images -maxdepth 1 -name '*.png' | wc -l)" -eq 600
test "$(find results -name 'pytorch_lora_weights.safetensors' | wc -l)" -eq 27
tar -I 'gzip -1' -cf formal-results.tar.gz.part results job.log plan.json
mv formal-results.tar.gz.part formal-results.tar.gz
sha256sum formal-results.tar.gz
'@
$hashOutput = $watch | ssh @formalSsh -p 30297 $formalHost 'tr -d "\r" | bash -s'
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$remoteHash = ($hashOutput -split '\s+')[0]
if ($remoteHash -notmatch '^[0-9a-f]{64}$') { throw 'Invalid archive SHA-256 from server' }

$download = Join-Path $formalLocal 'formal-results.tar.gz.part'
scp @formalSsh -P 30297 "${formalHost}:${formalRemote}/formal-results.tar.gz" $download
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ((Get-FileHash -LiteralPath $download).Hash -ne $remoteHash) { throw 'Archive SHA-256 mismatch' }
Move-Item -LiteralPath $download -Destination (Join-Path $formalLocal 'formal-results.tar.gz')
Write-Output 'Local archive verified before shutdown.'

ssh @formalSsh -p 30297 $formalHost 'cd /root/autodl-tmp/nailong-sd15-pilot/formal-20261204 && grep -qx complete results/stage && sync && /usr/bin/shutdown'
if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 255) { exit $LASTEXITCODE }
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    Start-Sleep -Seconds 5
    $reply = ssh @formalSsh -p 30297 $formalHost 'printf running' 2>&1
    $sshCode = $LASTEXITCODE
    if ($sshCode -eq 255 -and "$reply" -match 'Connection refused|Connection timed out') {
        Write-Output "Post-shutdown SSH check: $reply"
        exit 0
    }
}
throw 'The SSH endpoint did not confirm that the instance shut down.'
