param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
$work=Join-Path ([IO.Path]::GetTempPath()) ('roots-stream-patch-'+[guid]::NewGuid())
$utf8=[Text.UTF8Encoding]::new($false)
$paths=@('common/arg.cpp','src/llama-model-loader.cpp','ggml/src/ggml-backend.cpp','ggml/src/ggml-vulkan/ggml-vulkan-types.h','ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp')
$markers=@('roots-inference-host-override-v1','roots-inference-pinned-mmap-v1','roots-lookahead-submit-v1','roots-lookahead-concurrent-field-v1','roots-lookahead-sharing-v1')
try{
    New-Item -ItemType Directory -Force $work|Out-Null
    $script=Join-Path $work 'Apply-LlamaInferenceStream.ps1'
    $patch=[IO.File]::ReadAllText((Join-Path $PSScriptRoot '../scripts/Apply-LlamaInferenceStream.ps1')).Replace("`r`n","`n")
    [IO.File]::WriteAllText($script,$patch.Replace("`n","`r`n"),$utf8)
    foreach($relative in $paths){
        $dest=Join-Path $work $relative
        New-Item -ItemType Directory -Force (Split-Path $dest -Parent)|Out-Null
        $lines=git -C $source show "HEAD:$relative"
        if($LASTEXITCODE -ne 0){throw "Cannot read pinned $relative"}
        [IO.File]::WriteAllText($dest,($lines -join "`r`n")+"`r`n",$utf8)
    }
    & $script -SourceDir $work
    $hashes=@{}
    for($i=0;$i -lt $paths.Count;$i++){
        $file=Join-Path $work $paths[$i]
        $content=[IO.File]::ReadAllText($file)
        if([regex]::Matches($content,[regex]::Escape($markers[$i])).Count -ne 1){throw "Missing or duplicated patch marker: $file"}
        $hashes[$file]=(Get-FileHash $file).Hash
    }
    & $script -SourceDir $work
    foreach($file in $hashes.Keys){if((Get-FileHash $file).Hash -ne $hashes[$file]){throw "Patch is not idempotent: $file"}}
    Write-Host 'CRLF inference stream patch and idempotence passed.'
}finally{Remove-Item -LiteralPath $work -Recurse -Force}
