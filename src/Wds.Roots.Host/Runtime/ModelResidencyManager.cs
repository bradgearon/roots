using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace Wds.Roots.Host.Runtime;

internal sealed class ModelResidencySettings
{
    public bool PreferDirectIoOnSsd { get; set; }=true;
    public bool RequireQualifiedNativeStorage {get;set;}
    public int MaxPrefetchMiB { get; set; }=512;
    // Explicitly permits CPU-resident MoE experts. Dense GPU inference is unchanged.
    public bool AllowMoeHostExperts { get; set; }
    public int MoeCacheMiB { get; set; }
}
internal sealed record ModelEngineCapabilities(bool LoadMode,bool LegacyMmap,bool LegacyDirectIo,bool MoeCache,bool CpuMoe,bool NativeDirectStorage=false,bool LegacyNativeDirectStorage=false,bool NativeVulkanBar=false,bool PortableVulkanStorage=false,bool VulkanFastV3=false)
{
    internal static ModelEngineCapabilities Parse(string help)
    {
        bool Has(string name)=>Regex.IsMatch(help,@"(?<![\w-])"+Regex.Escape(name)+@"(?![\w-])",RegexOptions.CultureInvariant);
        return new(Has("--load-mode"),Has("--mmap")&&Has("--no-mmap"),Has("--direct-io"),Has("--moe-cache-mib"),Has("--cpu-moe"),help.Contains("wds-directstorage-cuda-v2",StringComparison.Ordinal),help.Contains("wds-directstorage-cuda-v1",StringComparison.Ordinal),(help.Contains("wds-vulkan-bar-v1",StringComparison.Ordinal)||help.Contains("wds-vulkan-bar-v2",StringComparison.Ordinal)),help.Contains("wds-vulkan-bar-v2",StringComparison.Ordinal),help.Contains("wds-vulkan-bar-fast-v3",StringComparison.Ordinal));
    }
}
internal sealed record ModelLoadPlan(string Arguments,string FallbackArguments,bool AutomaticDirectIo,
    IReadOnlyDictionary<string,string> Environment,string Fingerprint,string Mode)
{
    internal ModelLoadPlan BufferedFallback()=>this with {Arguments=FallbackArguments,AutomaticDirectIo=false,Mode="mapped-fallback",Environment=Environment.Concat(new[]{new KeyValuePair<string,string>("WDS_LLAMA_DIRECTSTORAGE","0"),new KeyValuePair<string,string>("WDS_LLAMA_DIRECTSTORAGE_FINAL","0"),new KeyValuePair<string,string>("WDS_LLAMA_VULKAN_BAR","0")}).GroupBy(p=>p.Key,StringComparer.OrdinalIgnoreCase).ToDictionary(g=>g.Key,g=>g.Last().Value,StringComparer.OrdinalIgnoreCase)};
}

// One owner of the load policy. The llama server itself owns immutable weight allocations and
// asynchronous backend uploads. No duplicate CUDA allocator, no guessed offsets or tensor rewriting.
internal sealed class ModelResidencyManager
{
    internal static Task<Wds.Roots.Api.Models.OptimizedModel> PrepareCompressedAsync(
        Wds.Roots.Api.Models.ModelOptimizationRequest request,CancellationToken ct)
        => Wds.Roots.Api.Models.ModelOptimizationApi.PrepareAsync(request,ct);
    const long MiB=1024L*1024;
    readonly Dictionary<string,ModelEngineCapabilities> capabilities=new(StringComparer.OrdinalIgnoreCase);
    readonly HashSet<string> warm=new(StringComparer.OrdinalIgnoreCase);
    // Rejection survives individual model owners and model switches in this host.
    static readonly System.Collections.Concurrent.ConcurrentDictionary<string,byte> rejectedDirect=new(StringComparer.OrdinalIgnoreCase);
    internal static void Quarantine(ModelLoadPlan plan)
    {
        if(plan.AutomaticDirectIo&&plan.Fingerprint.Length>0)
            rejectedDirect.TryAdd(plan.Fingerprint,0);
    }
    internal static bool IsQuarantined(string fingerprint)=>rejectedDirect.ContainsKey(fingerprint);
    internal static bool FinalAllocationRequested(string? value)=>value=="1";
    static string Fingerprint(string path){var f=new FileInfo(path);return f.FullName+"|"+f.Length+"|"+f.LastWriteTimeUtc.Ticks;}
    static string EngineIdentity(string exe)
    {
        var paths=new[]{"llama.dll","ggml-cuda.dll","ggml-vulkan.dll","ggml-base.dll","llama-server-impl.dll","dstorage.dll","dstoragecore.dll"}
            .Select(n=>Path.Combine(Path.GetDirectoryName(exe)!,n)).Where(File.Exists);
        return Fingerprint(exe)+"|"+string.Join("|",paths.Select(Fingerprint));
    }
    static bool HasArg(string args,params string[] names)=>names.Any(n=>Regex.IsMatch(args,@"(?:^|\s)"+Regex.Escape(n)+@"(?:\s|=|$)",RegexOptions.CultureInvariant));
    static bool HasEnv(IReadOnlyDictionary<string,string> env,params string[] names)=>names.Any(n=>env.Keys.Any(k=>k.Equals(n,StringComparison.OrdinalIgnoreCase))||System.Environment.GetEnvironmentVariable(n)!=null);
    internal static bool HasExplicitModel(string args,IReadOnlyDictionary<string,string> env)=>
        HasArg(args,"-m","--model","-hf","--hf-repo","--mmproj","--mmproj-url")||
        HasEnv(env,"LLAMA_ARG_MODEL","LLAMA_ARG_HF_REPO","LLAMA_ARG_MMPROJ","LLAMA_ARG_MMPROJ_URL");
    internal static string[] Files(string model,string? projector)
    {
        var paths=new List<string>{model};
        var m=Regex.Match(Path.GetFileName(model),@"^(.*)-(\d{5})-of-(\d{5})\.gguf$",RegexOptions.IgnoreCase|RegexOptions.CultureInvariant);
        if(m.Success&&int.TryParse(m.Groups[3].Value,out int count)&&count is >1 and <=1024){
            paths.Clear();
            for(int i=1;i<=count;i++){
                string path=Path.Combine(Path.GetDirectoryName(model)!,m.Groups[1].Value+"-"+i.ToString("D5")+"-of-"+count.ToString("D5")+".gguf");
                if(!File.Exists(path))throw new FileNotFoundException("Missing GGUF shard",path);
                paths.Add(path);
            }
        }
        if(projector!=null)paths.Add(projector);
        return paths.ToArray();
    }
    async Task<ModelEngineCapabilities> Capabilities(string exe,CancellationToken ct)
    {
        string key=EngineIdentity(exe);
        if(capabilities.TryGetValue(key,out var found))return found;
        using var process=new Process{StartInfo=new ProcessStartInfo(exe,"--help"){
            UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,
            WorkingDirectory=Path.GetDirectoryName(exe)!}};
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);deadline.CancelAfter(TimeSpan.FromSeconds(5));
        try{
            if(!process.Start())return new(false,false,false,false,false);
            var stdout=process.StandardOutput.ReadToEndAsync(deadline.Token);
            var stderr=process.StandardError.ReadToEndAsync(deadline.Token);
            await process.WaitForExitAsync(deadline.Token);
            var a=await stdout;var b=await stderr;
            if(process.ExitCode!=0)return new(false,false,false,false,false);
            var result=ModelEngineCapabilities.Parse(a+"\n"+b);
            capabilities[key]=result;return result;
        }catch(OperationCanceledException) when(!ct.IsCancellationRequested){return new(false,false,false,false,false);}
        catch(System.ComponentModel.Win32Exception){return new(false,false,false,false,false);}
        finally{try{if(!process.HasExited)process.Kill(true);}catch(InvalidOperationException){}catch(System.ComponentModel.Win32Exception){}}
    }
    internal static long PrefetchBudget(long available,int capMiB)
        =>Math.Min((long)Math.Clamp(capMiB,0,2048)*MiB,Math.Max(0,available-2048*MiB)/8);
    internal static bool ChooseDirect(ModelMedium medium,bool supported,bool requestedWarm,bool warm,bool rejected,long bytes,bool enabled)
        =>enabled&&supported&&!requestedWarm&&!warm&&!rejected&&bytes>=1024*MiB&&(medium is ModelMedium.Ssd or ModelMedium.Nvme);
    internal static bool ChooseNativeStorage(ModelMedium medium,bool advertised,bool gpu,bool enabled,bool warm,bool rejected,long bytes)
        =>advertised&&gpu&&enabled&&!warm&&!rejected&&bytes>=64*MiB&&(medium is ModelMedium.Ssd or ModelMedium.Nvme);
    // Experimental mode, explicitly selected once per host. The native loader
    // rechecks every file/shard; no size or warm-cache exclusion in this mode.
    internal static bool ChoosePortableVulkan(bool hasNvme,bool advertised,bool enabled,bool rejected,long bytes)
        =>hasNvme&&advertised&&enabled&&!rejected&&bytes>0;
    internal static void Apply(ProcessStartInfo start,ModelLoadPlan plan,int originalArguments)
    {
        while(start.ArgumentList.Count>originalArguments)start.ArgumentList.RemoveAt(start.ArgumentList.Count-1);
        foreach(string arg in plan.Arguments.Split(' ',StringSplitOptions.RemoveEmptyEntries))start.ArgumentList.Add(arg);
        foreach(var pair in plan.Environment)start.Environment[pair.Key]=pair.Value;
    }
    internal async Task<ModelLoadPlan> PrepareAsync(string exe,string args,string? path,string? projector,
        IReadOnlyDictionary<string,string> env,ModelResidencySettings settings,bool prefetch,CancellationToken ct)
    {
        var empty=new Dictionary<string,string>();
        if(path==null||!Path.GetExtension(path).Equals(".gguf",StringComparison.OrdinalIgnoreCase))
            return new("","",false,empty,"","engine-default");
        // Explicit model/load settings remain authoritative. Never infer the media of a different file.
        var files=Files(path,projector);
        var caps=await Capabilities(exe,ct);
        var metadata=await Task.Run(()=>{
            var media=files.Select(ModelStorage.Probe).Distinct().ToArray();
            var medium=media.Length==1?media[0]:ModelMedium.Mixed;
            long total=files.Sum(f=>new FileInfo(f).Length);
            return (medium,total,hasNvme:media.Contains(ModelMedium.Nvme),key:EngineIdentity(exe)+"|"+string.Join("|",files.Select(Fingerprint)));
        },ct);
        ct.ThrowIfCancellationRequested();
        var key=metadata.key;var medium=metadata.medium;
        bool explicitLoad=HasArg(args,"--load-mode","-lm","--mmap","--no-mmap","--direct-io","--no-direct-io","-dio","-ndio","--mlock")||
            HasEnv(env,"LLAMA_ARG_LOAD_MODE","LLAMA_ARG_MMAP","LLAMA_ARG_DIRECT_IO","LLAMA_ARG_MLOCK");
        string mapped=caps.LoadMode?" --load-mode mmap":caps.LegacyMmap?" --mmap":"";
        string direct=caps.LoadMode?" --load-mode dio":caps.LegacyDirectIo?" --direct-io":"";
        bool useMoe=!explicitLoad&&settings.AllowMoeHostExperts&&settings.MoeCacheMiB>0&&caps.MoeCache&&caps.CpuMoe&&
            !HasArg(args,"--cpu-moe","-cmoe","--n-cpu-moe","-ncmoe","--moe-cache-mib","--override-tensor","-ot")&&
            !HasEnv(env,"LLAMA_ARG_CPU_MOE","LLAMA_ARG_N_CPU_MOE","LLAMA_ARG_MOE_CACHE_MIB","LLAMA_ARG_OVERRIDE_TENSOR")&&
            GgufExpertCount.Read(path)>1;
        string extra=useMoe?" --cpu-moe --moe-cache-mib "+Math.Clamp(settings.MoeCacheMiB,1,65536):"";
        if(useMoe&&medium is not (ModelMedium.Ssd or ModelMedium.Nvme))empty["LLAMA_MOE_CACHE_DIRECT_IO"]="0";
        // MoE disk reads require mapped host experts; do not combine with full-file direct loading.
        string? overrideDs=env.FirstOrDefault(x=>x.Key.Equals("WDS_LLAMA_DIRECTSTORAGE",StringComparison.OrdinalIgnoreCase)).Value;
        overrideDs??=System.Environment.GetEnvironmentVariable("WDS_LLAMA_DIRECTSTORAGE");
        bool native=!explicitLoad&&!useMoe&&caps.LoadMode&&ChooseNativeStorage(medium,caps.NativeDirectStorage,true,
            settings.PreferDirectIoOnSsd&&overrideDs=="1",warm.Contains(key),IsQuarantined(key),metadata.total);
        // Windows b11960's ordinary dio flag does not guarantee unbuffered reads.
        // V2 preserves mapped allocation and replaces only eligible GPU tensor reads.
        string? overrideVk=env.FirstOrDefault(x=>x.Key.Equals("WDS_LLAMA_VULKAN_BAR",StringComparison.OrdinalIgnoreCase)).Value;
        overrideVk??=System.Environment.GetEnvironmentVariable("WDS_LLAMA_VULKAN_BAR");
        // v3 supports user-selected experimental fast loading. Keep the
        // older unqualified engines disabled; never interpret a v2 marker
        // as proof that the no-readback implementation is present.
        string? verifyVk=env.FirstOrDefault(x=>x.Key.Equals("WDS_LLAMA_VULKAN_BAR_VERIFY",StringComparison.OrdinalIgnoreCase)).Value;
        verifyVk??=System.Environment.GetEnvironmentVariable("WDS_LLAMA_VULKAN_BAR_VERIFY");
        bool requestVk=caps.VulkanFastV3&&settings.PreferDirectIoOnSsd&&overrideVk=="1"&&!settings.RequireQualifiedNativeStorage;
        if(caps.NativeVulkanBar&&overrideVk=="1"&&!requestVk)
            Console.WriteLine("RESIDENCY   experimental Vulkan storage not admitted by engine capability or qualification policy; using mapped weights");
        bool nativeVk=!explicitLoad&&!useMoe&&!native&&caps.LoadMode&&
            (caps.PortableVulkanStorage
                ? ChoosePortableVulkan(metadata.hasNvme,true,requestVk,IsQuarantined(key),metadata.total)
                : medium==ModelMedium.Nvme&&ChooseNativeStorage(medium,caps.NativeVulkanBar,true,requestVk,
                    warm.Contains(key),IsQuarantined(key),metadata.total));
        if(caps.NativeVulkanBar){
            empty["WDS_LLAMA_VULKAN_BAR"]=nativeVk?"1":"0";
            empty["WDS_LLAMA_VULKAN_BAR_VERIFY"]=nativeVk&&verifyVk=="1"?"1":"0";
        }
        bool useDirect=native||nativeVk||(!settings.RequireQualifiedNativeStorage&&!caps.NativeDirectStorage&&!caps.LegacyNativeDirectStorage&&!caps.NativeVulkanBar&&!explicitLoad&&!useMoe&&ChooseDirect(medium,direct.Length!=0,prefetch,warm.Contains(key),IsQuarantined(key),metadata.total,settings.PreferDirectIoOnSsd));
        if(!explicitLoad&&(caps.NativeDirectStorage||caps.LegacyNativeDirectStorage||settings.RequireQualifiedNativeStorage)){
            empty["WDS_LLAMA_DIRECTSTORAGE"]=native?"1":"0";
            // Shared final allocations are disabled in v2 until independently
            // qualified. The staged path keeps the ordinary mmap allocation.
            empty["WDS_LLAMA_DIRECTSTORAGE_FINAL"]="0";
            // Production launcher never performs full GPU weight readback.
            // The isolated hardware qualification script launches the engine directly.
            empty["WDS_LLAMA_DIRECTSTORAGE_VERIFY"]="0";
        }
        string selected=explicitLoad?"":(native||nativeVk)?mapped:useDirect?direct:mapped;
        string mode=explicitLoad?"explicit":native?"directstorage-requested":nativeVk?"vulkan-bar-requested":useDirect?"direct-io":mapped.Length>0?"mapped":"engine-default";
        if(!explicitLoad&&!useDirect&&(prefetch||medium==ModelMedium.Rotational)){
            long budget=PrefetchBudget(ModelStorage.AvailableRam(),settings.MaxPrefetchMiB);
            if(budget>0)await Task.Run(()=>WarmPrefix(files,budget,ct),ct);
        }
        Console.WriteLine($"RESIDENCY   storage={medium}; model={metadata.total/MiB:N0} MiB; load={mode}; moe-cache={(useMoe?settings.MoeCacheMiB:0)} MiB");
        return new(selected+extra,(explicitLoad?"":mapped)+extra,useDirect,empty,key,mode);
    }
    internal void RejectDirect(ModelLoadPlan plan)=>Quarantine(plan);
    internal void MarkReady(ModelLoadPlan plan)
    {
        if(plan.Fingerprint.Length==0)return;
        
        // A mapped successful load leaves reusable pages in the reclaimable OS cache.
        // A direct read is not proof of warm file-cache pages.
        if(plan.Mode is "mapped" or "mapped-fallback")warm.Add(plan.Fingerprint);
        if(warm.Count>64)warm.Clear();
    }
    [StructLayout(LayoutKind.Sequential)] struct Range{public IntPtr Address;public UIntPtr Bytes;}
    [DllImport("kernel32.dll")]static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll",SetLastError=true)]
    [return:MarshalAs(UnmanagedType.Bool)]
    static extern bool PrefetchVirtualMemory(IntPtr process,UIntPtr count,[In] Range[] ranges,uint flags);
    static void WarmPrefix(string[] files,long budget,CancellationToken ct)
    {
        if(!OperatingSystem.IsWindows()||!Environment.Is64BitProcess)return;
        foreach(string file in files){
            ct.ThrowIfCancellationRequested();if(budget<=0)break;
            try{
                long n=Math.Min(budget,new FileInfo(file).Length);if(n<=0)continue;
                using var mapping=MemoryMappedFile.CreateFromFile(file,FileMode.Open,null,0,MemoryMappedFileAccess.Read);
                const long block=64*MiB;
                for(long offset=0;offset<n;offset+=block){
                    ct.ThrowIfCancellationRequested();
                    long bytes=Math.Min(block,n-offset);
                    using var view=mapping.CreateViewAccessor(offset,bytes,MemoryMappedFileAccess.Read);
                    long address=view.SafeMemoryMappedViewHandle.DangerousGetHandle().ToInt64()+view.PointerOffset;
                    if(!PrefetchVirtualMemory(GetCurrentProcess(),new UIntPtr(1u),[new Range{Address=new IntPtr(address),Bytes=new UIntPtr((ulong)bytes)}],0))break;
                    budget-=bytes;
                }
            }catch(Exception e) when(e is IOException or UnauthorizedAccessException or EntryPointNotFoundException or ArgumentException or NotSupportedException){
                Console.WriteLine("RESIDENCY   optional cache warming unavailable; continuing normal load.");
            }
        }
    }
}

// Read bounded GGUF metadata only, never allocate a tensor or infer model type from its name.
// Unknown, unsupported or malformed metadata disables automatic expert configuration.
internal static class GgufExpertCount
{
    const long Limit=64L*1024*1024;
    internal static uint Read(string path)
    {
        try{
            using var f=File.OpenRead(path);using var r=new BinaryReader(f);
            if(r.ReadUInt32()!=0x46554747)return 0;
            uint version=r.ReadUInt32();if(version is not (2 or 3))return 0;
            r.ReadUInt64();ulong count=r.ReadUInt64();if(count>100000)return 0;
            for(ulong i=0;i<count;i++){
                if(f.Position>Limit)return 0;
                ulong length=r.ReadUInt64();if(length>4096||length>(ulong)(f.Length-f.Position))return 0;
                var key=System.Text.Encoding.UTF8.GetString(r.ReadBytes((int)length));uint type=r.ReadUInt32();
                if(key.EndsWith(".expert_count",StringComparison.Ordinal)&&type==4)return r.ReadUInt32();
                Skip(r,type,1);
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or OverflowException or ArgumentException){}
        return 0;
    }
    static void Skip(BinaryReader r,uint type,ulong count)
    {
        if(count>10_000_000)throw new InvalidDataException();
        if(type==8){for(ulong i=0;i<count;i++)Move(r,r.ReadUInt64());return;}
        if(type==9){
            if(count!=1)throw new InvalidDataException();
            uint item=r.ReadUInt32();ulong n=r.ReadUInt64();if(item==9)throw new InvalidDataException();Skip(r,item,n);return;
        }
        uint width=type switch{0 or 1 or 7=>1,2 or 3=>2,4 or 5 or 6=>4,10 or 11 or 12=>8,_=>throw new InvalidDataException()};
        Move(r,checked(count*width));
    }
    static void Move(BinaryReader r,ulong n){
        var f=r.BaseStream;if(n>(ulong)Math.Max(0,Math.Min(Limit,f.Length)-f.Position))throw new InvalidDataException();f.Position+=(long)n;
    }
}
