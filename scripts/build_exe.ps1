[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$SkipIconGen
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot ".venv-build"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$PyInstallerExe = Join-Path $VenvDir "Scripts\pyinstaller.exe"
$IconPath = Join-Path $RepoRoot "assets\slim_mesh.ico"
$SpecPath = Join-Path $RepoRoot "slim_mesh.spec"
$DistDir = Join-Path $RepoRoot "dist"
$BuildDir = Join-Path $RepoRoot "build"
$ExePath = Join-Path $DistDir "slim-mesh.exe"
$ShaPath = Join-Path $DistDir "slim-mesh.exe.sha256"

function Resolve-Python312 {
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyCmd) {
        $ver = (& $pyCmd.Source -3.12 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null)
        if ($LASTEXITCODE -eq 0 -and ($ver | Out-String).Trim() -eq "3.12") {
            return @{ Exe = $pyCmd.Source; PrefixArgs = @("-3.12") }
        }
    }

    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $pythonCmd) {
        $ver = (& $pythonCmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null)
        if ($LASTEXITCODE -eq 0 -and ($ver | Out-String).Trim() -eq "3.12") {
            return @{ Exe = $pythonCmd.Source; PrefixArgs = @() }
        }
    }

    throw "Python 3.12 is required to build slim-mesh.exe (neither 'py -3.12' nor a 3.12 'python' was found)."
}

function Find-SignTool {
    $cmd = Get-Command signtool.exe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    $kitsRoot = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
    if (Test-Path $kitsRoot) {
        $candidates = Get-ChildItem -Path $kitsRoot -Filter "signtool.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -match "\\x64\\signtool\.exe$" } |
            Sort-Object FullName -Descending
        if ($candidates) {
            return $candidates[0].FullName
        }
    }
    throw "Code signing was requested, but signtool.exe was not found on PATH or under Windows Kits 10."
}

Push-Location $RepoRoot
try {
    if ($Clean) {
        foreach ($dir in @($VenvDir, $BuildDir, $DistDir)) {
            if (Test-Path $dir) {
                Write-Host "Cleaning $dir ..."
                Remove-Item -Recurse -Force $dir
            }
        }
    }

    if (-not (Test-Path $VenvPython)) {
        $py312 = Resolve-Python312
        Write-Host "Creating isolated Python 3.12 build venv at $VenvDir ..."
        $venvArgs = @($py312.PrefixArgs + @("-m", "venv", $VenvDir))
        & $py312.Exe @venvArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create build virtual environment (exit code $LASTEXITCODE)."
        }
    }
    else {
        $venvVer = (& $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
        if ($LASTEXITCODE -ne 0 -or ($venvVer | Out-String).Trim() -ne "3.12") {
            throw "Existing .venv-build is not Python 3.12. Re-run with -Clean."
        }
    }

    Write-Host "Installing pinned build dependencies into .venv-build ..."
    & $VenvPython -m pip install -r (Join-Path $RepoRoot "requirements.txt") "pyinstaller==6.22.3" pillow
    if ($LASTEXITCODE -ne 0) {
        throw "pip install failed with exit code $LASTEXITCODE."
    }

    if (-not $SkipIconGen -or -not (Test-Path $IconPath)) {
        Write-Host "Generating icon at $IconPath ..."
        & $VenvPython (Join-Path $RepoRoot "scripts\generate_icon.py") --output $IconPath
        if ($LASTEXITCODE -ne 0) {
            throw "Icon generation failed with exit code $LASTEXITCODE."
        }
    }

    if (-not (Test-Path $PyInstallerExe)) {
        throw "PyInstaller executable not found at $PyInstallerExe."
    }

    Write-Host "Building slim-mesh.exe with PyInstaller ..."
    & $PyInstallerExe --noconfirm --clean $SpecPath
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE."
    }

    if (-not (Test-Path $ExePath)) {
        throw "Expected executable not produced at $ExePath."
    }

    $certPathRaw = [Environment]::GetEnvironmentVariable("SLIM_MESH_SIGN_CERT_PATH")
    $certThumbRaw = [Environment]::GetEnvironmentVariable("SLIM_MESH_SIGN_CERT_THUMBPRINT")
    $certPath = if ($null -ne $certPathRaw) { $certPathRaw.Trim() } else { "" }
    $certThumb = if ($null -ne $certThumbRaw) { $certThumbRaw.Trim() } else { "" }

    if (-not [string]::IsNullOrWhiteSpace($certPath) -or -not [string]::IsNullOrWhiteSpace($certThumb)) {
        $signTool = Find-SignTool
        $tsRaw = [Environment]::GetEnvironmentVariable("SLIM_MESH_SIGN_TIMESTAMP_URL")
        $timestampUrl = if ([string]::IsNullOrWhiteSpace($tsRaw)) {
            "http://timestamp.digicert.com"
        }
        else {
            $tsRaw.Trim()
        }

        $signArgs = @("sign", "/fd", "SHA256", "/tr", $timestampUrl, "/td", "SHA256")
        if (-not [string]::IsNullOrWhiteSpace($certPath)) {
            if (-not (Test-Path $certPath)) {
                throw "Signing certificate file not found: $certPath"
            }
            $signArgs += @("/f", $certPath)
            $certPwdRaw = [Environment]::GetEnvironmentVariable("SLIM_MESH_SIGN_CERT_PASSWORD")
            if (-not [string]::IsNullOrWhiteSpace($certPwdRaw)) {
                $signArgs += @("/p", $certPwdRaw.Trim())
            }
        }
        else {
            $signArgs += @("/sha1", $certThumb)
        }
        $signArgs += $ExePath

        Write-Host "Signing $ExePath with signtool.exe ..."
        & $signTool @signArgs
        if ($LASTEXITCODE -ne 0) {
            throw "signtool.exe failed with exit code $LASTEXITCODE."
        }
    }
    else {
        Write-Host "Skipping code signing (SLIM_MESH_SIGN_CERT_PATH / SLIM_MESH_SIGN_CERT_THUMBPRINT not set)."
    }

    $sha256 = (Get-FileHash -Path $ExePath -Algorithm SHA256).Hash.ToLowerInvariant()
    $shaLine = "$sha256  slim-mesh.exe`n"
    [System.IO.File]::WriteAllText($ShaPath, $shaLine, [System.Text.UTF8Encoding]::new($false))

    Write-Host "Build succeeded: $ExePath"
    Write-Host "SHA256: $sha256 ($ShaPath)"
}
finally {
    Pop-Location
}
