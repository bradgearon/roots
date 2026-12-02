// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Host.Runtime;

// These grants are translation-only. A bearer-authenticated LAN mobile
// connection may enroll its own public Iroh ID, not grant intelligence,
// Tree, Axon access or third-party work. The Iroh handshake later proves
// possession of the endpoint key. A persistent deny marker wins over all
// grants, including a subsequent authenticated LAN reconnect.
internal sealed class TranslationDeviceBinding(string data)
{
    readonly string root=Path.Combine(data,"intelligence","internal-mesh","translation-devices");
    readonly object gate=new();
    internal static bool Valid(string? id)=>id is {Length:64}&&id.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    internal bool Allowed(string id,bool enroll)
    {
        if(!Valid(id))return false;
        lock(gate){
            try{
                Directory.CreateDirectory(root);
                if(File.Exists(Path.Combine(root,id+".deny")))return false;
                string allow=Path.Combine(root,id+".allow");
                if(File.Exists(allow))return true;
                string manual=Path.Combine(Path.GetDirectoryName(root)!,"allowed-devices.txt");
                if(File.Exists(manual)&&new FileInfo(manual).Length<=65536&&File.ReadLines(manual).Contains("iroh "+id,StringComparer.Ordinal))return true;
                if(!enroll||Directory.EnumerateFiles(root,"*.allow").Take(128).Count()>=128)return false;
                using(var file=new FileStream(allow,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                    file.WriteByte(1);file.Flush(true);
                }
                if(!OperatingSystem.IsWindows())File.SetUnixFileMode(allow,UnixFileMode.UserRead|UnixFileMode.UserWrite);
                return !File.Exists(Path.Combine(root,id+".deny"));
            }catch(IOException){return false;}catch(UnauthorizedAccessException){return false;}
        }
    }
}
