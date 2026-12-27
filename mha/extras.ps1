param([string]$Python="python",[string]$Prefix='', [string]$Winners='runs/p216/winner.json')
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    foreach ($job in @(
        'main warm_fdcheck --cases fdcheck.json',
        'near warm_near --seeds 5 --rounds 15 --seed-warmup 0.25',
        'neartrace warm_neartrace --seeds 3 --rounds 7 --seed-warmup 0.25',
        'fanin fanin --seeds 5 --rounds 20 --seed-warmup 0.25',
        'grid grid --cases p216_single.json --seed-warmup 0.25'
    )) {
        $cfg=$job.Split(' ')
        $id=$Prefix+$cfg[1]
        $cfg[1]=$id
        if ($cfg[0] -eq 'grid') { $cfg+=@('--winners',$Winners) }
        Start-Sleep -Seconds 45
        & $Python budget.py @cfg --preheat 4 > "$id.log"
        if ($LASTEXITCODE -ne 0) { throw "Run $id stopped" }
        Get-Content "$id.log" -Tail 1
    }
} finally {
    Pop-Location
}
