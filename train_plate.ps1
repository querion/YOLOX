# Train plate detector on Windows with PYTHONPATH and ninja PATH set correctly.
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent
$env:PYTHONPATH = $repoRoot
$env:PATH = "$repoRoot\venv_yolox\Scripts;$env:PATH"

$python = "$repoRoot\venv_yolox\Scripts\python.exe"

& $python tools/train.py -f exps/example/q_anpr/yolox_nano_plate.py -d 1 -b 64 --fp16 -o -c models/yolox_nano.pth @args
