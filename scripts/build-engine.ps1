# Build the C++ engine and its Python extension (slaythespire.pyd) with clang-cl.
#
#   powershell -ExecutionPolicy Bypass -File scripts\build-engine.ps1 [-Clean] [-Config Release]
#       [-BuildDir engine\build-<name>] [-Lto] [-ProfileGenerate <dir>] [-ProfileUse <file.profdata>]
#
# -Lto, -ProfileGenerate and -ProfileUse are engine/CMakeLists.txt's STS_LTO, STS_PROFILE_GENERATE and STS_PROFILE_USE
# (ThinLTO over the whole engine and PGO; scripts\build-engine-pgo.ps1 runs the whole PGO build). -BuildDir builds
# elsewhere than engine\build, so a running training keeps its loaded engine; such an engine is used by putting its
# python directory first on PYTHONPATH, or copied over engine\build\python when nothing has it loaded.
#
# Needs Visual Studio Build Tools 2022 (headers, libraries, linker) and LLVM (clang-cl).
# The extension lands in engine\build\python, which setup-env.ps1 put on sys.path.
# In a test copy (a git worktree made by scripts\test-copy.ps1) there is no .venv: the build then
# takes the tools from the main repo's .venv and still builds into the copy's own engine\build.
# -Venv picks another venv directory.
param(
    [switch]$Clean,
    [string]$Config = 'Release',
    [string]$Venv = '',
    [string]$BuildDir = '',
    [switch]$Lto,
    [string]$ProfileGenerate = '',
    [string]$ProfileUse = ''
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$engine = Join-Path $repo 'engine'
$build = if ($BuildDir) { if ([IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $repo $BuildDir } } else { Join-Path $engine 'build' }
$extra = @()
if ($Lto) { $extra += '-DSTS_LTO=ON' }
if ($ProfileGenerate) { $extra += "-DSTS_PROFILE_GENERATE=$($ProfileGenerate -replace '\\', '/')" }
if ($ProfileUse) { $extra += "-DSTS_PROFILE_USE=$($ProfileUse -replace '\\', '/')" }
$extraArgs = ($extra | ForEach-Object { "`"$_`"" }) -join ' '
if (-not $Venv) {
    $Venv = Join-Path $repo '.venv'
    if (-not (Test-Path $Venv)) {
        # A git worktree: its common .git directory sits in the main repo.
        $common = (& git -C $repo rev-parse --path-format=absolute --git-common-dir).Trim()
        $Venv = Join-Path (Split-Path -Parent $common) '.venv'
    }
}
$venv = Join-Path $Venv 'Scripts'
$py = Join-Path $venv 'python.exe'
$cmake = Join-Path $venv 'cmake.exe'
$ninja = Join-Path $venv 'ninja.exe'
$vcvars = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat'
$llvm = 'C:\Program Files\LLVM\bin'

foreach ($p in @($py, $cmake, $ninja, $vcvars, (Join-Path $llvm 'clang-cl.exe'))) {
    if (-not (Test-Path $p)) { throw "missing: $p (run scripts\setup-env.ps1 / install the toolchain)" }
}
if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }
New-Item -ItemType Directory -Force $build | Out-Null

$pybindDir = (& $py -m pybind11 --cmakedir).Trim()

# cmd.exe quoting is fragile, so the MSVC environment is set up in a generated batch file.
$bat = Join-Path $build '_build.bat'
@"
@echo off
call "$vcvars" >NUL || exit /b 1
set "PATH=$llvm;%PATH%"
"$cmake" -S "$engine" -B "$build" -G Ninja -DCMAKE_MAKE_PROGRAM="$ninja" -DCMAKE_BUILD_TYPE=$Config -DCMAKE_CXX_COMPILER=clang-cl -DPython_EXECUTABLE="$py" -Dpybind11_DIR="$pybindDir" $extraArgs || exit /b 1
"$cmake" --build "$build" --parallel || exit /b 1
"@ | Set-Content -Encoding ascii -Path $bat

& cmd.exe /c "`"$bat`""
if ($LASTEXITCODE -ne 0) { throw "engine build failed (exit $LASTEXITCODE)" }
Get-ChildItem (Join-Path $build 'python') -Filter 'slaythespire*.pyd' | ForEach-Object { "built: $($_.FullName)" }
