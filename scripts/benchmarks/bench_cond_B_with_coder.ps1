Set-Location (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe scripts\benchmarks\bench_berry_llm.py "condB_coder_loaded_ctx8192" 8192 200
