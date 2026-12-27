param([string]$Python="python",[string]$Prefix='warm_', [string]$Winners='runs/p216/winner.json')
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    foreach ($mode in 'p48','cache','scan','ragged','edge','trace','p216','refined') {
        $id=$Prefix+$mode
        $task=$mode
        $cfg=if ($mode -in 'trace','cache','p48','p216') {@('--seeds','3','--rounds','7')} else {@('--seeds','5','--rounds','15')}
        if ($mode -eq 'p48') { $task='main'; $cfg+=@('--cap','48','--cases','p48.json','--winners',$Winners) }
        if ($mode -eq 'p216') { $task='main'; $cfg+=@('--cases','p216_single.json','--winners',$Winners,'--seed-offset','1000') }
        Start-Sleep -Seconds 45
        & $Python budget.py $task $id --preheat 4 @cfg > "$id.log"
        if ($LASTEXITCODE -ne 0) { throw "Run $id stopped" }
        Get-Content "$id.log" -Tail 1
    }
} finally {
    Pop-Location
}
