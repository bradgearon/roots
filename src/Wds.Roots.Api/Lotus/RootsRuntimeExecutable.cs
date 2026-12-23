// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

public static class RootsRuntimeExecutable
{
    public static bool IsRoots(string? path)=>path!=null &&
        (Path.GetFileName(path).Equals("roots.exe",StringComparison.OrdinalIgnoreCase) ||
         Path.GetFileName(path).Equals("roots",StringComparison.Ordinal));

    public static string Resolve(string? repository=null)
    {
        string name=OperatingSystem.IsWindows()?"roots.exe":"roots";
        string? configured=Environment.GetEnvironmentVariable("ROOTS_RUNTIME_EXE");
        if(!string.IsNullOrWhiteSpace(configured)){
            string path=Path.GetFullPath(configured);
            if(!IsRoots(path)||!File.Exists(path))throw new FileNotFoundException("ROOTS_RUNTIME_EXE must point to the built Roots executable.",path);
            return path;
        }
        foreach(string origin in new[]{repository??Directory.GetCurrentDirectory(),AppContext.BaseDirectory}){
            for(DirectoryInfo? dir=new DirectoryInfo(Path.GetFullPath(origin));dir!=null;dir=dir.Parent){
                foreach(string candidate in new[]{
                    Path.Combine(dir.FullName,"build","rax-ordered","Release",name),
                    Path.Combine(dir.FullName,"build","rax-ordered",name),
                    Path.Combine(dir.FullName,"bin",name),Path.Combine(dir.FullName,name)})
                    if(File.Exists(candidate)&&(OperatingSystem.IsWindows()||new FileInfo(candidate).Length>4096))
                        return candidate;
            }
        }
        throw new FileNotFoundException("Build the Roots native runtime or set ROOTS_RUNTIME_EXE.");
    }
}
