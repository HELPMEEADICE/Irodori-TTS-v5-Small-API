# Run from a fresh source tree using Windows PowerShell 5.1 or PowerShell 7.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (Test-Path build_venv) { throw 'build_venv already exists. Use a fresh copy.' }
New-Item -ItemType Directory -Force cache/runtime | Out-Null
$env:TEMP = $env:TMP = (Resolve-Path cache/runtime).Path
Add-Type -AssemblyName System.IO.Compression.FileSystem
function Get-VerifiedArchive($url,$name,$sha) {
    $target = Join-Path $env:TEMP $name
    if (!(Test-Path $target) -or (Get-FileHash $target).Hash -ne $sha) {
        curl.exe -fL --retry 5 -o $target $url
        if ($LASTEXITCODE -or (Get-FileHash $target).Hash -ne $sha) {throw "Failed to verify $name"}
    }
    return $target
}
$python = Get-VerifiedArchive 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' python.zip 4ACBED6DD1C744B0376E3B1CF57CE906F9DC9E95E68824584C8099A63025A3C3
$pip = Get-VerifiedArchive 'https://files.pythonhosted.org/packages/81/58/267b69da183283de67d6f1567dca30b7725f556a5a96451a096e426097e4/pip-26.3.1-py3-none-any.whl' pip.zip 5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb
$runtime = Join-Path $PWD build_venv
[IO.Compression.ZipFile]::ExtractToDirectory($python,$runtime)
[IO.Compression.ZipFile]::ExtractToDirectory($pip,"$runtime\Lib\site-packages")
# Explicit paths avoid importing user site packages even without -s.
"python312.zip`r`n.`r`nLib/site-packages`r`n.." | Set-Content build_venv/python312._pth -Encoding ascii
function Invoke-PortablePip {
    & .\build_venv\python.exe -s -X utf8 -m pip --isolated --cache-dir cache/runtime @args
    if ($LASTEXITCODE) { throw 'pip failed' }
}
Invoke-PortablePip install --no-compile setuptools==80.10.2 wheel==0.48.0 packaging==26.4
Invoke-PortablePip install --no-compile --no-build-isolation -r requirements-lock.txt
Invoke-PortablePip check
Get-ChildItem -File build_venv/Scripts | Remove-Item
& .\check_env.bat --no-pause
exit $LASTEXITCODE
