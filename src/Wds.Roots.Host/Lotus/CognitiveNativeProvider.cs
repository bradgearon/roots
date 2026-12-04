// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Host;

// Ordinary Lotus requests use the experimental native provider. Local
// settings take precedence; otherwise resolve the known patched build and a
// compatible, already-installed GGUF from the shared AI runtime. The network
// cannot name a file, executable, download URL, or process argument.
internal static class CognitiveNativeProvider
{
    internal sealed record Selection(PoeticProvider? Settings,string? Block);
    internal static Selection Resolve(IntelligenceModelMapping? mapping=null)
    {
        try{
            if(mapping==null&&File.Exists(PoeticProvider.SettingsPath))return new(PoeticProvider.Read(),null);
            mapping??=new(IntelligenceModelMapping.Native);
            mapping.Validate();
            if(mapping.Backend!=IntelligenceModelMapping.Native)return new(null,"lotus_experimental_provider_invalid");
            PoeticProvider? legacy=null;
            if(File.Exists(PoeticProvider.SettingsPath)){
                try{legacy=PoeticProvider.Read();}catch(Exception e) when(e is IOException or ArgumentException or InvalidOperationException or System.Text.Json.JsonException){}
            }
            string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "Roots","engines","llama-quest-b11960-build","bin");
            string? engine=mapping.EnginePath??new[]{Path.Combine(root,"Release","llama-server.exe"),Path.Combine(root,"llama-server.exe")}
                .FirstOrDefault(File.Exists)??legacy?.EnginePath;
            if(engine==null||!File.Exists(engine))return new(null,"lotus_experimental_engine_missing");
            Selection Select(string model,bool explicitlyConfigured=false)
            {
                if(!File.Exists(model))return new(null,"lotus_experimental_model_missing");
                // A bounded metadata hint selects the cache adapter; it is not a file verification.
                // An explicitly configured model is trusted even if its architecture is unfamiliar.
                string architecture=ReadArchitecture(model)??"unknown";
                if(!explicitlyConfigured&&!IntelligenceCacheLayout.Supports(architecture))return new(null,"lotus_experimental_model_missing");
                if(mapping.CacheMode==IntelligenceCacheLayout.Paged&&!IntelligenceCacheLayout.SupportsSparse(architecture))
                    return new(null,"lotus_cache_mode_unsupported");
                var layout=IntelligenceCacheLayout.Select(architecture!,mapping.CacheMode,mapping.GpuLayers,mapping.QuestPages);
                var provider=layout.Configure(engine,model,mapping.GpuLayers,mapping.RetainPages) with{StateProfile=mapping.StateProfile};
                provider.Validate();return new(provider,null);
            }
            if(mapping.ModelPath!=null)return Select(mapping.ModelPath,true);
            if(legacy!=null){var previous=Select(legacy.ModelPath);if(previous.Settings!=null)return previous;}
            string models=Path.Combine(AiRuntimeRoot.Resolve(),"models","llm");
            if(!Directory.Exists(models))return new(null,"lotus_experimental_model_missing");
            var options=new EnumerationOptions{RecurseSubdirectories=true,MaxRecursionDepth=2,
                AttributesToSkip=FileAttributes.ReparsePoint,IgnoreInaccessible=true};
            var candidates=Directory.EnumerateFiles(models,"*.gguf",options).Take(256)
                .Select(p=>new FileInfo(p))
                .Where(f=>f.Length is >=1024 and <=32L*1024*1024*1024&&
                    !f.Name.Contains("mmproj",StringComparison.OrdinalIgnoreCase)&&
                    !f.Name.Contains("-of-",StringComparison.OrdinalIgnoreCase)&&
                    !f.Name.Contains("-base",StringComparison.OrdinalIgnoreCase)&&
                    !f.Name.Contains("embedding",StringComparison.OrdinalIgnoreCase))
                // Prefer the installed Six Stars Gemma E4B for an unconfigured
                // cognitive mapping; its GGUF architecture is still validated.
                .OrderBy(f=>f.Name.Equals(ResidentCognitiveBackend.ModelFile,StringComparison.OrdinalIgnoreCase)?0:1)
                .ThenBy(f=>f.Length).ThenBy(f=>f.FullName,StringComparer.Ordinal);
            foreach(var file in candidates){
                var candidate=Select(file.FullName);
                if(candidate.Settings!=null)return candidate;
            }
            return new(null,"lotus_experimental_model_missing");
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException or System.Text.Json.JsonException){
            return new(null,"lotus_experimental_provider_invalid");
        }
    }

    // Bounded metadata hint for selecting the cache adapter, not asset verification.
    // Actual loading is delegated to the configured engine.
    internal static string? ReadArchitecture(string path)
    {
        try{
            using var stream=File.OpenRead(path);
            using var reader=new BinaryReader(stream);
            if(reader.ReadUInt32()!=0x46554747||reader.ReadUInt32() is not (2 or 3))return null;
            _=reader.ReadUInt64();
            ulong count=reader.ReadUInt64();
            const long limit=2*1024*1024;
            string Text()
            {
                ulong n=reader.ReadUInt64();
                if(n>4096||n>(ulong)Math.Max(0,Math.Min(stream.Length,limit)-stream.Position))throw new InvalidDataException();
                return System.Text.Encoding.UTF8.GetString(reader.ReadBytes((int)n));
            }
            void Skip(ulong n)
            {
                if(n>(ulong)Math.Max(0,Math.Min(stream.Length,limit)-stream.Position))throw new InvalidDataException();
                stream.Seek((long)n,SeekOrigin.Current);
            }
            int Width(uint t)=>t switch{0 or 1 or 7=>1,2 or 3=>2,4 or 5 or 6=>4,10 or 11 or 12=>8,_=>0};
            for(ulong i=0;i<Math.Min(count,128UL)&&stream.Position<limit;i++){
                string key=Text();uint type=reader.ReadUInt32();
                if(key=="general.architecture")return type==8?Text():null;
                if(type==8){Skip(reader.ReadUInt64());continue;}
                if(type==9){
                    uint item=reader.ReadUInt32();ulong n=reader.ReadUInt64();
                    if(item==8&&n<=4096){for(ulong j=0;j<n;j++)Skip(reader.ReadUInt64());continue;}
                    int width=Width(item);
                    if(width==0||n>(ulong)limit/(uint)width)return null;
                    Skip(n*(uint)width);continue;
                }
                int size=Width(type);if(size==0)return null;Skip((uint)size);
            }
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidDataException){}
        return null;
    }
}
