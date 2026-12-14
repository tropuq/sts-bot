# One-time Python environment setup for sts-bot on Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup-env.ps1 [-SkipTorch] [-Cuda] [-Cpu -Venv .venv-cpu]
#
# Creates .venv, installs requirements.txt and PyTorch for ROCm (RX 9070 XT = gfx1201) or, with -Cuda,
# for an NVIDIA card, or with -Cpu PyTorch for the CPU alone (with MKL),
# and adds a .pth file so the repo, the vendored engine and the built extension import
# without installing anything. -Venv names the venv's folder (default .venv).
# Why -Cpu: the ROCm build has no MKL and multiplies small matrices on CPU with 6 busy threads whatever
# torch.set_num_threads says, so CPU workers there lose about 3/4 of their CPU. Jobs that keep their networks on
# the CPU run with .venv-cpu\Scripts\python on Windows (scripts\setup-env.ps1 -Cpu -Venv .venv-cpu).
param(
    [string]$Python = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    [string]$Venv = '.venv',
    [switch]$SkipTorch,
    [switch]$Cuda,
    [switch]$Cpu
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $repo $Venv
$py = Join-Path $venv 'Scripts\python.exe'

if (-not (Test-Path $py)) {
    Write-Output "Creating venv in $venv"
    & $Python -m venv $venv
}
& $py -m pip install --disable-pip-version-check --upgrade pip wheel
& $py -m pip install --disable-pip-version-check -r (Join-Path $repo 'requirements.txt')

if ($Cpu -and -not $SkipTorch) {
    & $py -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cpu "torch==2.12.0"
} elseif ($Cuda -and -not $SkipTorch) {
    & $py -m pip install --disable-pip-version-check --index-url https://download.pytorch.org/whl/cu130 "torch==2.12.0"
} elseif (-not $SkipTorch) {
    # AMD's official index for Windows ROCm wheels; PyPI stays available for torch's own deps.
    & $py -m pip install --disable-pip-version-check `
        --index-url https://repo.amd.com/rocm/whl-multi-arch/ `
        --extra-index-url https://pypi.org/simple `
        "torch[device-gfx1201]==2.12.0+rocm7.14.1"
}

$site = & $py -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
$paths = @($repo, (Join-Path $repo 'engine'), (Join-Path $repo 'engine\build\python'))
Set-Content -Encoding ascii -Path (Join-Path $site 'sts-bot.pth') -Value $paths
Write-Output "Wrote $(Join-Path $site 'sts-bot.pth')"
& $py -c "import sys; print('python', sys.version)"
