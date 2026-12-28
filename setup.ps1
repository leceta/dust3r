# Windows x64, uv, Git and an NVIDIA driver compatible with CUDA 12.8.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

function Assert-CommandSuccess {
    if ($LASTEXITCODE -ne 0) { throw "Setup failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path .venv/Scripts/python.exe)) {
    uv venv --python 3.11
    Assert-CommandSuccess
}
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match --index-url https://pypi.org/simple -r requirements.lock
Assert-CommandSuccess

$revision = 'f5209afc300cec36239a7ac992263f36847bbba0'
if (-not (Test-Path vendor/mast3r)) {
    git clone https://github.com/naver/mast3r.git vendor/mast3r
    Assert-CommandSuccess
    git -C vendor/mast3r checkout --detach $revision
    Assert-CommandSuccess
}
if ((git -C vendor/mast3r rev-parse HEAD) -ne $revision) {
    throw "Expected MASt3R revision $revision. Preserve local changes before updating vendor/mast3r."
}
git -C vendor/mast3r submodule update --init --recursive
Assert-CommandSuccess

$expected = 'E28F91B488554653E2B46DDAE9C78C1143E0BCB2E27D3E26CDB0B717F1568EB2'
if (-not (Test-Path mast3r.pth)) {
    curl.exe -fsSL --retry 3 https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -o mast3r.pth.part
    Assert-CommandSuccess
    if ((Get-FileHash mast3r.pth.part).Hash -ne $expected) { throw "Checkpoint checksum mismatch" }
    Rename-Item -LiteralPath mast3r.pth.part -NewName mast3r.pth
} elseif ((Get-FileHash mast3r.pth).Hash -ne $expected) {
    throw "Existing mast3r.pth checksum mismatch. Inspect the file before proceeding."
}
Write-Host 'Setup complete. Double-click Start.cmd to open the app.'
