# Run scripts one after another, rerunning any that crash. The ROCm build for this GPU
# (gfx1032) is unofficial and sometimes dies with an access violation inside amdhip64;
# every script resumes from its checkpoints, so a rerun only repeats a minute or so of work.
# Usage, from the repo root: powershell -File scripts\run_queue.ps1 04_pretrain 05_finetune_hg2
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$names)
foreach ($name in $names) {
    for ($try = 1; $try -le 6; $try++) {
        Write-Output "=== $name, attempt $try, $(Get-Date -Format 'HH:mm')"
        & .\venv\Scripts\python.exe -u "scripts\$name.py" 2>&1 | Where-Object { "$_" -notmatch 'WARNING' } | ForEach-Object { "$_" }
        if ($LASTEXITCODE -eq 0) { break }
        Write-Output "=== $name exited with $LASTEXITCODE"
        Start-Sleep -Seconds 20
    }
    if ($LASTEXITCODE -ne 0) { Write-Output "=== giving up on $name"; exit 1 }
}
