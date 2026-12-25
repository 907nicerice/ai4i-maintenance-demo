$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$folder = Join-Path $env:LOCALAPPDATA 'AI4I'
$file = Join-Path $folder 'deepseek.dpapi'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (!(Test-Path -LiteralPath $python)) {
    throw '未找到 .venv。请先在项目根目录按 README 创建 Python 3.12 虚拟环境并安装依赖。'
}

if (!(Test-Path -LiteralPath $file)) {
    & (Join-Path $PSScriptRoot 'configure_deepseek.ps1')
    if ($LASTEXITCODE -ne 0) { exit 1 }
}

$secret = Get-Content -LiteralPath $file | ConvertTo-SecureString
$env:DEEPSEEK_API_KEY = ([System.Net.NetworkCredential]::new('', $secret)).Password.Trim()
if (!$env:DEEPSEEK_API_KEY) { throw 'DeepSeek 密钥为空。' }

if (!$env:DEEPSEEK_BASE_URL) { $env:DEEPSEEK_BASE_URL = 'https://agi.tongji.edu.cn/v1' }
if (!$env:DEEPSEEK_MODEL) { $env:DEEPSEEK_MODEL = 'DeepSeek-V4.1-Flash' }

try {
    & $python -m src.agent.check_api
    if ($LASTEXITCODE -ne 0) {
        throw 'DeepSeek 校验失败。请运行 .\configure_deepseek.ps1 -Reset 更新密钥。'
    }

    $env:AI4I_MODE = 'deepseek-demo'
    if (Test-Path 'knowledge_base/cards.json') { $env:AI4I_MODE = 'live' }

    & $python -m streamlit run app/main.py --server.address localhost --server.port 8520
    exit $LASTEXITCODE
} finally {
    Remove-Item Env:DEEPSEEK_API_KEY -ErrorAction SilentlyContinue
}
