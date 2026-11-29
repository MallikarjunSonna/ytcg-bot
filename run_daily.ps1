# Daily YTCG job (run by Windows Task Scheduler): make and upload today's Shorts.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Make sure the local LLM server is up.
try { Invoke-RestMethod http://localhost:11434/api/tags -TimeoutSec 5 | Out-Null }
catch { Start-Process ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep -Seconds 10 }

& "$PSScriptRoot\.venv\Scripts\python.exe" -m ytcg run
exit $LASTEXITCODE
