$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Get-ProjectArchive($Name, $Url, $Executable) {
    $Destination = Join-Path '.tools' $Name
    if (Get-ChildItem -Path $Destination -Recurse -Filter $Executable -ErrorAction SilentlyContinue) {
        return
    }
    $Archive = ".tools/$Name.zip"
    & curl.exe -fL --connect-timeout 20 --retry 2 --retry-max-time 90 -o $Archive $Url
    if ($LASTEXITCODE) { throw "Download failed: $Url" }
    Expand-Archive -LiteralPath $Archive -DestinationPath $Destination -Force
}

function Invoke-Checked($Executable, $Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE) { throw "$Executable exited with $LASTEXITCODE" }
}

New-Item -ItemType Directory -Force '.tools', 'assets/source', 'assets/models' | Out-Null
Get-ProjectArchive 'uv' 'https://github.com/astral-sh/uv/releases/download/0.13.13/uv-x86_64-pc-windows-msvc.zip' 'uv.exe'
Get-ProjectArchive 'ffmpeg' 'https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-essentials_build.zip' 'ffprobe.exe'
Get-ProjectArchive 'mediamtx' 'https://github.com/bluenviron/mediamtx/releases/download/v1.22.1/mediamtx_v1.22.1_windows_amd64.zip' 'mediamtx.exe'
if (!(Test-Path -LiteralPath 'assets/source/person-bicycle-car-detection.mp4')) {
    Invoke-Checked 'curl.exe' @('-fL', '--retry', '2', '-o', 'assets/source/person-bicycle-car-detection.mp4',
        'https://github.com/intel-iot-devkit/sample-videos/raw/master/person-bicycle-car-detection.mp4')
}
foreach ($Model in @('yolo26n', 'yolo26n-seg')) {
    if (!(Test-Path -LiteralPath "assets/models/$Model.pt")) {
        Invoke-Checked 'curl.exe' @('-fL', '--retry', '2', '-o', "assets/models/$Model.pt",
            "https://github.com/ultralytics/assets/releases/download/v8.4.0/$Model.pt")
    }
}
$Uv = '.tools/uv/uv.exe'
Invoke-Checked $Uv @('python', 'install', '3.12.16')
if (!(Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    Invoke-Checked $Uv @('venv', '--python', '3.12.16')
}
Invoke-Checked $Uv @('sync', '--locked')
$ProjectPython = '.venv/Scripts/python.exe'
Invoke-Checked $ProjectPython @('-m', 'ivs', 'prepare')
Invoke-Checked $ProjectPython @('-m', 'ivs', 'build')
Invoke-Checked $ProjectPython @('-m', 'ivs', 'environment', '--output', 'results/environment.json')
