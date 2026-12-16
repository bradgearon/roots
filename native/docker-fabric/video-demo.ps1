param(
    [Parameter(Mandatory=$true)][string]$SubmitExe,
    [string]$PipeName = "video"
)
$ErrorActionPreference = "Stop"
$SubmitExe = (Resolve-Path $SubmitExe).Path
$temp = [System.IO.Path]::GetTempFileName()
function Invoke-Program([string[]]$Lines) {
    [System.IO.File]::WriteAllLines($temp, $Lines, [System.Text.Encoding]::ASCII)
    $reply = (& $SubmitExe $PipeName $temp | Out-String)
    if ($LASTEXITCODE -ne 0) { throw $reply }
    return $reply
}
function Read-Generation([string]$Reply) {
    if ($Reply -notmatch '(?m)^OK .* generation=([0-9a-f]{32})\r?$') { throw $Reply }
    return $Matches[1]
}
try {
    $lines = @("alloc.segmented x 1 64", "fill x 0xff204080")
    # 512 x 512 BGRA test card. Each stripe is four scan lines.
    for ($i=0; $i -lt 8; $i++) {
        $rgb = 0x100000 + $i * 0x102010
        $color = "0xff{0:x6}" -f $rgb
        $lines += "exec.range x $($i*8192) 8192 mad:0:$color"
    }
    $lines += "publish x video_demo"
    $gen = Read-Generation (Invoke-Program $lines)
    Write-Host "Synthetic 512x512 BGRA channel published. Press R in the tuner. Ctrl+C stops updates."
    $i = 0
    while ($true) {
        $color = "0xff{0:x6}" -f (0x102040 + ($i % 32) * 0x010203)
        $gen = Read-Generation (Invoke-Program @(
            "acquire.write.range x video_demo $gen 0 8192",
            "exec.range x 0 8192 mad:0:$color",
            "commit x"
        ))
        $i++
        Start-Sleep -Milliseconds 150
    }
} finally {
    Remove-Item $temp -ErrorAction SilentlyContinue
    # Published buffer remains available for inspection.
}
