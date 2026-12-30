@echo off
setlocal
set "FWF_SELF=%~f0"
set "FWF_SOURCE=%~dp0"
powershell.exe -NoProfile -Command "$body=[IO.File]::ReadAllText($env:FWF_SELF); & ([scriptblock]::Create(($body -split ('#--POWER'+'SHELL--'),2)[1]))"
if errorlevel 1 (
  echo Installation or startup failed. Please check the messages above.
  if not defined CI pause
  exit /b 1
)
exit /b 0
#--POWERSHELL--
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$revision = 'f02a5bc5db19d63d4727a0c4257d106bb767b857'
$root = Join-Path $env:LOCALAPPDATA "FutureWorkFinder\$revision"
$src = Join-Path $root "FutureWork-Finder-$revision"
$py = Join-Path $root 'env\Scripts\python.exe'
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed with exit code $LASTEXITCODE" } }
function Find-Python {
  foreach ($v in '3.12','3.13') {
    foreach ($key in 'HKCU:', 'HKLM:') {
      $reg = "$key\Software\Python\PythonCore\$v\InstallPath"
      if (Test-Path $reg) {
        $exe = Join-Path ((Get-Item $reg).GetValue('')) 'python.exe'
        if (Test-Path $exe) { return $exe }
      }
    }
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
      try { $exe = & py.exe "-$v" -c "import sys; print(sys.executable)" 2>$null } catch { continue }
      if ($exe -and (Test-Path $exe)) { return $exe }
    }
  }
  $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
  if ($cmd -and $cmd.Source -notlike '*WindowsApps*') {
    & $cmd.Source -c "import sys;sys.exit(sys.version_info[:2] not in [(3,12),(3,13)])"
    if ($LASTEXITCODE -eq 0) { return $cmd.Source }
  }
}
New-Item -ItemType Directory -Path $root -Force | Out-Null
Set-Location -LiteralPath $root
if (!(Test-Path $py)) {
  $python = Find-Python
  if (!$python) {
    Write-Host 'Installing Python 3.12 for this user with Windows Package Manager'
    & winget.exe install --id Python.Python.3.12 --exact --scope user --source winget
    Check-Exit
    $python = Find-Python
    if (!$python) { throw 'Python was installed. Restart the launcher to refresh your environment.' }
  }
  & $python -m venv env
  Check-Exit
}
if (!(Test-Path 'source.ready')) {
  Write-Host 'Downloading FutureWork Finder'
  Invoke-WebRequest -UseBasicParsing "https://codeload.github.com/Zubair-DLCS/FutureWork-Finder/zip/$revision" -OutFile app.zip
  Expand-Archive -LiteralPath app.zip -DestinationPath $root -Force
  if (!(Test-Path "$src\app.py")) { throw 'Missing app.py' }
  New-Item -ItemType File source.ready | Out-Null
}
Set-Location -LiteralPath $src
if (!(Test-Path "$root\base.ready")) {
  & $py -m pip install --disable-pip-version-check -r requirements.txt
  Check-Exit
  New-Item -ItemType File "$root\base.ready" | Out-Null
}
foreach ($name in 'expanded','control','full-expanded','full-control') {
  $archive = Join-Path $env:FWF_SOURCE "$name.zip"
  if ((Test-Path -LiteralPath $archive) -and !(Test-Path "$root\$name.ready")) {
    Write-Host "Setting up optional SciBERT model $name"
    & $py -m futurework.full $archive
    Check-Exit
    & $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
    Check-Exit
    & $py -m pip install -r requirements-scibert.txt
    Check-Exit
    & $py -m futurework.scibert
    Check-Exit
    New-Item -ItemType File "$root\$name.ready" | Out-Null
  }
}
Write-Host 'Starting FutureWork Finder. Keep this window open.'
& $py -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
Check-Exit
