// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections;

namespace Wds.Roots.Host;

// Resolve the existing CUDA 13 toolkit and the independently pinned cuDNN
// archive before loading ORT's provider. Windows CUDA 13 uses bin\x64.
// Only the Roots host process PATH is changed, at first voice inference.
internal static class SurfaceVoiceCudaRuntime
{
    private const string CudnnVersion="9.21.1.3";
    private const string CudnnArchiveSha="a511373690548296fb75897a259f58a44f2419c89e848e5c46030ee0bd369bf4";
    private static readonly string[] CudaFiles=["cudart64_13.dll","cublas64_13.dll","cublasLt64_13.dll","cufft64_12.dll"];
    private static readonly string[] CudnnFiles=["cudnn64_9.dll","cudnn_graph64_9.dll","cudnn_ops64_9.dll",
        "cudnn_adv64_9.dll","cudnn_heuristic64_9.dll","cudnn_engines_precompiled64_9.dll","cudnn_engines_runtime_compiled64_9.dll"];
    private static bool HasFiles(string path,string[] files)=>
        Path.IsPathFullyQualified(path)&&files.All(name=>File.Exists(Path.Combine(path,name)));
    private static string? Override(string variable,string[] files){
        string? value=Environment.GetEnvironmentVariable(variable)?.Trim();
        if(string.IsNullOrEmpty(value))return null;
        if(!HasFiles(value,files))throw new InvalidOperationException(variable+" must name an absolute directory containing the required DLL family.");
        return Path.GetFullPath(value);
    }
    private static IEnumerable<string> ToolkitBins(string? root){
        if(string.IsNullOrWhiteSpace(root)||!Path.IsPathFullyQualified(root))yield break;
        yield return Path.Combine(root,"bin","x64");
        yield return Path.Combine(root,"bin");
    }
    private static string ResolveCuda(){
        var custom=Override("ROOTS_VOICE_READING_CUDA_BIN",CudaFiles);
        if(custom!=null)return custom;
        // Prefer the already selected compatible toolkit; otherwise look for
        // installed CUDA 13 versions without installing or changing anything.
        var roots=new List<string>();
        var selected=Environment.GetEnvironmentVariable("CUDA_PATH");
        if(!string.IsNullOrWhiteSpace(selected))roots.Add(selected);
        var versions=Environment.GetEnvironmentVariables().Cast<DictionaryEntry>()
            .Where(e=>e.Key is string key&&key.StartsWith("CUDA_PATH_V13_",StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(e=>Version.TryParse("13."+((string)e.Key)["CUDA_PATH_V13_".Length..].Replace('_','.'),out var v)?v:new Version(0,0));
        foreach(var e in versions)if(e.Value is string path)roots.Add(path);
        string installed=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
            "NVIDIA GPU Computing Toolkit","CUDA");
        if(Directory.Exists(installed)){
            roots.AddRange(Directory.EnumerateDirectories(installed,"v13.*")
                .OrderByDescending(p=>Version.TryParse(Path.GetFileName(p)[1..],out var v)?v:new Version(0,0)));
        }
        foreach(string dir in roots.SelectMany(ToolkitBins).Distinct(StringComparer.OrdinalIgnoreCase))
            if(HasFiles(dir,CudaFiles))return dir;
        foreach(string dir in (Environment.GetEnvironmentVariable("PATH")??"").Split(Path.PathSeparator,StringSplitOptions.RemoveEmptyEntries)){
            string clean=dir.Trim().Trim('"');
            if(HasFiles(clean,CudaFiles))return Path.GetFullPath(clean);
        }
        throw new InvalidOperationException("CUDA 13 x64 runtime DLLs not found. Use the existing CUDA 13 toolkit or set ROOTS_VOICE_READING_CUDA_BIN to its bin\\x64 directory.");
    }
    private static string ResolveCudnn(){
        var custom=Override("ROOTS_VOICE_READING_CUDNN_BIN",CudnnFiles);
        if(custom!=null)return custom;
        string root=Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Roots","voice-reading-runtime","cudnn-"+CudnnVersion+"-cuda13-win-x64");
        string marker=Path.Combine(root,".roots-archive-sha256");
        string bin=Path.Combine(root,"bin");
        if(!File.Exists(marker)||!string.Equals(File.ReadAllText(marker).Trim(),CudnnArchiveSha,StringComparison.OrdinalIgnoreCase)||
            !HasFiles(bin,CudnnFiles))
            throw new InvalidOperationException("Pinned cuDNN 9 runtime not ready. Run scripts\\Ensure-VoiceReadingRuntime.ps1 or launch-speech.cmd --discover-voices; then restart Roots.");
        return bin;
    }
    internal static void Configure(){
        if(!OperatingSystem.IsWindows())return;
        string cuda=ResolveCuda(),cudnn=ResolveCudnn();
        string path=Environment.GetEnvironmentVariable("PATH")??"";
        Environment.SetEnvironmentVariable("PATH",cudnn+Path.PathSeparator+cuda+Path.PathSeparator+path,
            EnvironmentVariableTarget.Process);
        Console.WriteLine("Roots neural reading CUDA DLL directory: "+cuda);
        Console.WriteLine("Roots neural reading cuDNN DLL directory: "+cudnn);
    }
}
