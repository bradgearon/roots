using System.Buffers.Binary;
using Wds.Roots.Host.Runtime;
static void Check(bool yes,string message){if(!yes)throw new Exception(message);}
const long MiB=1024*1024;
byte[] Descriptor(int bus){var b=new byte[36];BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(28),bus);return b;}
byte[] Penalty(bool penalty){var b=new byte[12];BinaryPrimitives.WriteUInt32LittleEndian(b.AsSpan(4),12);b[8]=(byte)(penalty?1:0);return b;}
Check(ModelStorage.Classify(Descriptor(17),null)==ModelMedium.Nvme,"NVMe");
Check(ModelStorage.Classify(Descriptor(11),Penalty(false))==ModelMedium.Ssd,"SATA SSD");
Check(ModelStorage.Classify(Descriptor(11),Penalty(true))==ModelMedium.Rotational,"HDD");
Check(ModelStorage.Classify(Descriptor(15),Penalty(false))==ModelMedium.Unknown,"Virtual device unknown");
Check(ModelStorage.Classify(Descriptor(11),null)==ModelMedium.Unknown,"Missing seek penalty unknown");
Check(ModelResidencyManager.ChooseDirect(ModelMedium.Nvme,true,false,false,false,2048*MiB,true),"cold SSD");
foreach(var m in new[]{ModelMedium.Unknown,ModelMedium.Mixed,ModelMedium.Rotational,ModelMedium.Remote})
    Check(!ModelResidencyManager.ChooseDirect(m,true,false,false,false,2048*MiB,true),"non SSD");
Check(!ModelResidencyManager.ChooseDirect(ModelMedium.Ssd,true,true,false,false,2048*MiB,true),"warm hint");
Check(!ModelResidencyManager.ChooseDirect(ModelMedium.Ssd,true,false,false,true,2048*MiB,true),"rejected direct");
Check(ModelResidencyManager.PrefetchBudget(1024*MiB,512)==0,"low RAM");
Check(ModelResidencyManager.PrefetchBudget(3072*MiB,512)==128*MiB,"budget");
Check(ModelResidencyManager.PrefetchBudget(64*1024*MiB,512)==512*MiB,"cap");
var c=ModelEngineCapabilities.Parse("--load-mode MODE --moe-cache-mib N --cpu-moe");
Check(c.LoadMode&&c.MoeCache&&c.CpuMoe&&!c.LegacyDirectIo,"capability check");
Check(!ModelEngineCapabilities.Parse("--no-direct-io").LegacyDirectIo,"negative flag is not positive support");
string path=Path.Combine(Path.GetTempPath(),Guid.NewGuid()+".gguf");
try{
    using(var w=new BinaryWriter(File.Create(path))){
        w.Write(0x46554747u);w.Write(3u);w.Write(0UL);w.Write(1UL);
        byte[] key=System.Text.Encoding.UTF8.GetBytes("qwen.expert_count");w.Write((ulong)key.Length);w.Write(key);w.Write(4u);w.Write(64u);
    }
    Check(GgufExpertCount.Read(path)==64,"GGUF expert metadata");
    File.WriteAllBytes(path,new byte[]{1,2,3});Check(GgufExpertCount.Read(path)==0,"malformed GGUF");
    Console.WriteLine("Actual test-file storage: "+ModelStorage.Probe(path));
}finally{File.Delete(path);}
Console.WriteLine("Model residency policy checks passed.");

Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-directstorage-cuda-v2").NativeDirectStorage,"native build capability");
Check(!ModelEngineCapabilities.Parse("--load-mode MODE").NativeDirectStorage,"stock engine is not DirectStorage");
Check(ModelResidencyManager.ChooseNativeStorage(ModelMedium.Nvme,true,true,true,false,false,128*MiB),"small native model");
Check(!ModelResidencyManager.ChooseNativeStorage(ModelMedium.Ssd,false,true,true,false,false,2048*MiB),"unpatched engine");
Check(!ModelResidencyManager.ChooseNativeStorage(ModelMedium.Ssd,true,false,true,false,false,2048*MiB),"CPU mode");
Check(!ModelResidencyManager.ChooseNativeStorage(ModelMedium.Rotational,true,true,true,false,false,2048*MiB),"rotational disk");
var directPlan=new ModelLoadPlan(" --load-mode none"," --load-mode mmap",true,new Dictionary<string,string>{{"WDS_LLAMA_DIRECTSTORAGE","1"}},"test","directstorage-requested");
var info=new System.Diagnostics.ProcessStartInfo("llama-server");
info.ArgumentList.Add("-m");info.ArgumentList.Add("spark.gguf");
ModelResidencyManager.Apply(info,directPlan,2);
ModelResidencyManager.Apply(info,directPlan.BufferedFallback(),2);
Check(info.ArgumentList.SequenceEqual(new[]{"-m","spark.gguf","--load-mode","mmap"})&&info.Environment["WDS_LLAMA_DIRECTSTORAGE"]=="0","retry removes previous mode and disables direct storage");

Check(!ModelResidencyManager.FinalAllocationRequested(null)&&!ModelResidencyManager.FinalAllocationRequested("0")&&ModelResidencyManager.FinalAllocationRequested("1"),"final shared allocator requires explicit opt-in");
Check(info.Environment["WDS_LLAMA_DIRECTSTORAGE_FINAL"]=="0","mapped retry disables final allocator");
ModelResidencyManager.Quarantine(directPlan);
Check(ModelResidencyManager.IsQuarantined("test"),"native load rejection survives manager lifetime");

Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-directstorage-cuda-v1") is {NativeDirectStorage:false,LegacyNativeDirectStorage:true},"old experimental binary not admitted");

Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-vulkan-bar-v1") is {NativeVulkanBar:true,NativeDirectStorage:false},"native Vulkan build marker is separate from CUDA");
Check(!ModelEngineCapabilities.Parse("--load-mode MODE").NativeVulkanBar,"stock Vulkan binary does not advertise BAR adapter");
Check(info.Environment["WDS_LLAMA_VULKAN_BAR"]=="0","mapped retry disables Vulkan BAR");

Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-vulkan-bar-v2") is {NativeVulkanBar:true,PortableVulkanStorage:true,NativeDirectStorage:false},"portable Vulkan v2 marker");
Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-vulkan-bar-v1") is {NativeVulkanBar:true,PortableVulkanStorage:false},"legacy Vulkan marker");
Check(ModelResidencyManager.ChoosePortableVulkan(true,true,true,false,1),"small NVMe model eligible");
Check(!ModelResidencyManager.ChoosePortableVulkan(false,true,true,false,128*MiB),"unconfirmed NVMe excluded");
Check(!ModelResidencyManager.ChoosePortableVulkan(true,true,false,false,128*MiB),"explicit opt-in required");
Check(!ModelResidencyManager.ChoosePortableVulkan(true,true,true,true,128*MiB),"quarantine preserved");

Check(ModelEngineCapabilities.Parse("--load-mode MODE wds-vulkan-bar-v2 wds-vulkan-bar-fast-v3") is {NativeVulkanBar:true,PortableVulkanStorage:true,VulkanFastV3:true},"new fast storage capability");
Check(!ModelEngineCapabilities.Parse("--load-mode MODE wds-vulkan-bar-v2").VulkanFastV3,"old v2 does not imply fast storage support");
