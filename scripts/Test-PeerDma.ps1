param(
    [ValidatePattern('^[A-Za-z]$')][string]$Drive='R',
    [string]$Report=(Join-Path $PWD 'peer-dma-report.json')
)
$ErrorActionPreference='Stop'
$warnings=[System.Collections.Generic.List[string]]::new()
function Collect([string]$Name,[scriptblock]$Action) {
    try { & $Action } catch { $warnings.Add("${Name}: $($_.Exception.Message)"); return $null }
}
$board=Collect 'board' { Get-CimInstance Win32_BaseBoard | Select-Object Manufacturer,Product }
$disk=Collect 'disk' { Get-Partition -DriveLetter $Drive | Get-Disk | Select-Object Number,FriendlyName,BusType,Size,Location }
$nics=Collect 'adapters' { Get-NetAdapter -Physical | Select-Object Name,InterfaceDescription,Status,LinkSpeed }
$rdma=Collect 'rdma' { Get-NetAdapterRdma | Select-Object Name,InterfaceDescription,Enabled,OperationalState }
$nicPci=Collect 'adapter PCI' { Get-NetAdapterHardwareInfo | Select-Object Name,InterfaceDescription,Segment,Bus,Device,Function,PciExpressCurrentLinkSpeed,PciExpressCurrentLinkWidth }
$pci=Collect 'PCI paths' {
    Get-PnpDevice -PresentOnly | Where-Object {
        $_.InstanceId -like 'PCI\*' -and $_.Class -in @('Display','Net','SCSIAdapter','HDC','System')
    } | ForEach-Object {
        $dev=$_
        $loc=Get-PnpDeviceProperty -InstanceId $dev.InstanceId -KeyName 'DEVPKEY_Device_LocationPaths' -ErrorAction SilentlyContinue
        [pscustomobject]@{Class=$dev.Class;Name=$dev.FriendlyName;LocationPaths=@($loc.Data)}
    }
}
$smi=Get-Command nvidia-smi -ErrorAction SilentlyContinue
$topology=if($smi){Collect 'NVIDIA topology' { & $smi.Source topo -m 2>&1 | ForEach-Object { "$_" } }}
$vkInfo=Get-Command vulkaninfo -ErrorAction SilentlyContinue
if(!$vkInfo -and $env:VULKAN_SDK){
    $candidate=Join-Path $env:VULKAN_SDK 'Bin\vulkaninfo.exe'
    if(Test-Path $candidate){$vkInfo=Get-Command $candidate}
}
$vkStatus='not_available'
$vkLines=@()
if($vkInfo) {
    try {
        $raw=@(& $vkInfo.Source 2>&1 | ForEach-Object { "$_" })
        if($LASTEXITCODE -eq 0) {
            $vkStatus='queried'
            $vkLines=@($raw | Select-String -Pattern 'GPU id|GPU[0-9]+:|deviceName\s*=|driverName\s*=|VK_NV_external_memory_rdma|externalMemoryRDMA|RDMA_CAPABLE|pciDomain\s*=|pciBus\s*=|pciDevice\s*=|pciFunction\s*=' | ForEach-Object {$_.Line.Trim()})
        } else {$vkStatus='query_failed';$warnings.Add("vulkaninfo exit $LASTEXITCODE")}
    } catch {$vkStatus='query_failed';$warnings.Add($_.Exception.Message)}
}
$result=[ordered]@{
    schema=1; drive=$Drive; board=@($board); storage=@($disk)
    adapters=@($nics); rdma=@($rdma); adapter_pci=@($nicPci); pci_paths=@($pci)
    nvidia_topology=@($topology); vulkan_status=$vkStatus; vulkan_capability_lines=$vkLines
    peer_dma_qualified=$false; actual_peer_transfers=0
    warnings=@($warnings.ToArray())
}
$json=$result | ConvertTo-Json -Depth 8
$json | Set-Content -LiteralPath $Report -Encoding utf8
$json
Write-Host "Report: $Report"
