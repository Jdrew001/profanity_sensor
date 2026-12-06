$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'

Push-Location -LiteralPath $project
try {
    $options = @(
        '--onefile', '--windowed', '--noupx',
        '--name', 'Profanity Sensor',
        '--icon', (Join-Path $project 'censor_stream/ui/app.ico'),
        '--specpath', 'build',
        '--paths', '.',
        '--add-data', "${project}/config.toml:.",
        '--add-data', "${project}/LICENSE:.",
        '--collect-data', 'censor_stream',
        '--collect-data', 'pocketsphinx',
        '--collect-data', 'faster_whisper',
        '--collect-binaries', 'ctranslate2',
        '--hidden-import', 'huggingface_hub._snapshot_download',
        '--exclude-module', 'playwright',
        '--exclude-module', 'pytest',
        'tools/windows_app.py'
    )
    & $python -m PyInstaller @options
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE." }
} finally {
    Pop-Location
}
