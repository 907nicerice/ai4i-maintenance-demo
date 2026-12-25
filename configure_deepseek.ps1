param([switch]$Reset)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$folder = Join-Path $env:LOCALAPPDATA 'AI4I'
$file = Join-Path $folder 'deepseek.dpapi'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (!(Test-Path -LiteralPath $python)) {
    throw '未找到 .venv。请先在项目根目录按 README 创建 Python 3.12 虚拟环境并安装依赖。'
}

if (!$env:DEEPSEEK_BASE_URL) { $env:DEEPSEEK_BASE_URL = 'https://agi.tongji.edu.cn/v1' }
if (!$env:DEEPSEEK_MODEL) { $env:DEEPSEEK_MODEL = 'DeepSeek-V4.1-Flash' }

function Test-DeepSeekSecret {
    param([Parameter(Mandatory = $true)][System.Security.SecureString]$Secret)
    $env:DEEPSEEK_API_KEY = ([System.Net.NetworkCredential]::new('', $Secret)).Password.Trim()
    try {
        & $python -m src.agent.check_api
        return ($LASTEXITCODE -eq 0)
    } finally {
        Remove-Item Env:DEEPSEEK_API_KEY -ErrorAction SilentlyContinue
    }
}

if ((Test-Path -LiteralPath $file) -and !$Reset) {
    $stored = Get-Content -LiteralPath $file | ConvertTo-SecureString
    if (Test-DeepSeekSecret -Secret $stored) {
        Write-Host "DeepSeek API 密钥有效且接口可用，已保存在 DPAPI 加密存储中。"
        Write-Host "无需重复输入。需要更换密钥时运行：.\configure_deepseek.ps1 -Reset"
        exit 0
    }
    Write-Host "已保存的密钥校验失败（可能已撤销或余额/网络异常）。"
    Write-Host "请运行：.\configure_deepseek.ps1 -Reset"
    exit 1
}

for ($attempt = 1; $attempt -le 3; $attempt++) {
    Write-Host "请输入新的 DeepSeek API Key（同济人工智能服务平台或 DeepSeek 开放平台）。输入内容会隐藏，不会显示在屏幕上或写入代码仓库。"
    $secret = Read-Host 'DeepSeek API Key' -AsSecureString
    $plain = ([System.Net.NetworkCredential]::new('', $secret)).Password.Trim()
    if (!$plain) {
        Write-Host "密钥为空，请重试。"
        continue
    }
    if (!$plain.StartsWith('sk-') -or $plain.Length -lt 20) {
        Write-Host "格式不符合 API Key（通常以 sk- 开头）。请从 API Key 页面重新复制。"
        $plain = $null
        continue
    }
    $plain = $null

    Write-Host "正在调用 API 验证密钥、接口地址、模型和 JSON 请求格式……"
    Write-Host "  当前接口：$env:DEEPSEEK_BASE_URL"
    Write-Host "  当前模型：$env:DEEPSEEK_MODEL"
    if (Test-DeepSeekSecret -Secret $secret) {
        New-Item -ItemType Directory -Force -Path $folder | Out-Null
        ConvertFrom-SecureString $secret | Set-Content -LiteralPath $file -Encoding ascii
        Write-Host "验证成功。密钥已用当前 Windows 用户的 DPAPI 加密保存："
        Write-Host "  $file"
        Write-Host "未写入项目目录，也未写入 Git。"
        exit 0
    }
    Write-Host "校验失败。请确认密钥有效、账户有可用额度，且当前网络可访问该接口。"
}

throw '三次输入都未通过验证。请确认密钥和 API 状态后重试。'
