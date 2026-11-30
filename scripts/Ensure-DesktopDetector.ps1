[CmdletBinding()]
param([switch]$NoModel)
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$base=Join-Path $env:LOCALAPPDATA 'Roots\surface-detector'
$runtime=Join-Path $base 'ort-1.22.0-dml-1.15.4'
$cache=Join-Path $env:LOCALAPPDATA 'Roots\models\PP-OCRv6_medium_det_onnx'
$model=Join-Path $cache 'inference.onnx'
$sha='eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1'
function Get-PinnedNuget([string]$name,[string]$version,[string]$destination) {
    $id=$name.ToLowerInvariant()
    $archive="$destination.zip"
    $uri="https://api.nuget.org/v3-flatcontainer/$id/$version/$id.$version.nupkg"
    Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $archive -TimeoutSec 180
    Expand-Archive -LiteralPath $archive -DestinationPath $destination
    Remove-Item -LiteralPath $archive -Force
}
try {
    [void](New-Item -ItemType Directory -Force -Path $base)
    $required=@('include\onnxruntime_cxx_api.h','include\onnxruntime_c_api.h','bin\onnxruntime.dll','bin\DirectML.dll')
    $ready=$true
    foreach($file in $required){if(-not(Test-Path -LiteralPath (Join-Path $runtime $file) -PathType Leaf)){$ready=$false}}
    if(-not $ready) {
        if(Test-Path -LiteralPath $runtime){throw "Incomplete pinned detector runtime at $runtime; not overwriting it."}
        $stage=Join-Path $base ([Guid]::NewGuid().ToString('N'))
        try {
            [void](New-Item -ItemType Directory -Path $stage)
            Write-Host 'Roots detector: downloading pinned ONNX Runtime DirectML 1.22.0 and DirectML 1.15.4.'
            $ort=Join-Path $stage 'ort';$dml=Join-Path $stage 'dml';$output=Join-Path $stage 'runtime'
            Get-PinnedNuget 'Microsoft.ML.OnnxRuntime.DirectML' '1.22.0' $ort
            Get-PinnedNuget 'Microsoft.AI.DirectML' '1.15.4' $dml
            [void](New-Item -ItemType Directory -Path (Join-Path $output 'bin') -Force)
            Copy-Item -LiteralPath (Join-Path $ort 'build\native\include') -Destination (Join-Path $output 'include') -Recurse
            Get-ChildItem -LiteralPath (Join-Path $ort 'runtimes\win-x64\native') -Filter '*.dll' | Copy-Item -Destination (Join-Path $output 'bin')
            $direct=Get-ChildItem -LiteralPath $dml -Recurse -File -Filter 'DirectML.dll' |
                Where-Object { $_.FullName -match '[\\/](x64(-win)?|win-x64)[\\/]' } | Select-Object -First 1
            if(-not $direct){throw 'Pinned DirectML package has no x64 runtime.'}
            Copy-Item -LiteralPath $direct.FullName -Destination (Join-Path $output 'bin\DirectML.dll')
            foreach($file in $required){if(-not(Test-Path -LiteralPath (Join-Path $output $file))){throw "Missing runtime asset $file"}}
            Move-Item -LiteralPath $output -Destination $runtime
        }finally{if(Test-Path -LiteralPath $stage){Remove-Item -LiteralPath $stage -Recurse -Force}}
    }
    if(-not $NoModel){
        [void](New-Item -ItemType Directory -Force -Path $cache)
        if(Test-Path -LiteralPath $model){
            if((Get-FileHash -Algorithm SHA256 -LiteralPath $model).Hash.ToLowerInvariant() -ne $sha){
                throw 'Existing detector model hash differs; not replacing the file.'
            }
        }else{
            $temp="$model.$([Guid]::NewGuid().ToString('N')).tmp"
            try {
                Write-Host 'Roots detector: downloading PP-OCRv6 Medium Detection (62 MB).'
                Invoke-WebRequest -UseBasicParsing -Uri 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx/resolve/main/inference.onnx' -OutFile $temp -TimeoutSec 180
                if((Get-FileHash -Algorithm SHA256 -LiteralPath $temp).Hash.ToLowerInvariant() -ne $sha){throw 'Pinned detector SHA256 mismatch.'}
                Move-Item -LiteralPath $temp -Destination $model
            }finally{if(Test-Path -LiteralPath $temp){Remove-Item -LiteralPath $temp -Force}}
        }
    }
    Write-Host "Roots detector: pinned runtime ready at $runtime"
    exit 0
}catch{
    Write-Warning ("Roots detector: "+$_.Exception.Message)
    exit 1
}
