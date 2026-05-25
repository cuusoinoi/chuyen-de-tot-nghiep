# Xuất bao_cao.md → HTML hoặc PDF (Pandoc)
# Chạy từ thư mục gốc đồ án:
#   .\scripts\export_bao_cao.ps1
#   .\scripts\export_bao_cao.ps1 -Format pdf   # cần MiKTeX / pdflatex

param(
    [ValidateSet("html", "pdf")]
    [string]$Format = "html"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path $PSScriptRoot -Parent
Set-Location $RepoRoot

$PandocCandidates = @(
    "$env:LOCALAPPDATA\Pandoc\pandoc.exe",
    "$env:ProgramFiles\Pandoc\pandoc.exe"
)
$Pandoc = $PandocCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Pandoc) {
    Write-Error @"
Không tìm thấy pandoc.exe.
Cài: winget install --id JohnMacFarlane.Pandoc -e
Sau đó mở terminal mới hoặc thêm vào PATH:
  $env:LOCALAPPDATA\Pandoc
"@
}

$ResourcePath = ".;reports;runs"
$Common = @(
    "bao_cao.md",
    "--resource-path=$ResourcePath"
    # Không --toc: tránh mục lục Pandoc trùng / chiếm đầu trang
)

if ($Format -eq "html") {
    $Out = Join-Path $RepoRoot "bao_cao.html"
    $Css = Join-Path $RepoRoot "scripts\bao_cao_export.css"
    $Header = Join-Path $RepoRoot "scripts\pandoc_bao_cao_header.html"
    # Không --metadata title: tránh dòng "Bao cao" thừa trước tiêu đề # trong .md
    & $Pandoc @Common -o $Out --standalone `
        --include-in-header=$Header `
        --css=$Css
    Write-Host "Đã tạo: $Out"
    Write-Host "Mở trong Edge/Chrome. Nếu chữ vẫn nhỏ: Ctrl+0 (zoom 100%) hoặc Ctrl++."
    Write-Host "In PDF: Ctrl+P → Microsoft Print to PDF, Scale 100%, margins Default."
    Start-Process $Out
}
else {
    $Out = Join-Path $RepoRoot "bao_cao.pdf"
    & $Pandoc @Common -o $Out -V geometry:margin=2.5cm
    Write-Host "Đã tạo: $Out"
}
