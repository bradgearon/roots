using System.Text;
using System.Text.RegularExpressions;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Owner-local log, independent of the workspace journal (including preflight).
internal sealed class DevelopmentDiagnostics
{
    internal const int Limit=512*1024;
    readonly object gate=new();
    readonly string path;
    internal DevelopmentDiagnostics(string meshDirectory,Guid run)
    {
        if(run==Guid.Empty)throw new ArgumentException("Development run identity.");
        path=Path.Combine(meshDirectory,"DevelopmentDiagnostics",run.ToString("N"),"diagnostics.log");
    }
    internal string PathName=>path;
    internal string GenerationPath=>Path.Combine(Path.GetDirectoryName(path)!,"generation.log");
    internal StreamWriter OpenGeneration()
    {
        string dir=Path.GetDirectoryName(path)!;
        PoeticProvider.EnsurePrivate(Path.GetDirectoryName(dir)!);
        PoeticProvider.EnsurePrivate(dir);
        var stream=new FileStream(GenerationPath,FileMode.Append,FileAccess.Write,FileShare.Read);
        if(!OperatingSystem.IsWindows())File.SetUnixFileMode(GenerationPath,UnixFileMode.UserRead|UnixFileMode.UserWrite);
        return new StreamWriter(stream,new UTF8Encoding(false)){AutoFlush=true};
    }
    internal static string Clean(string text,int limit)
    {
        text=Regex.Replace(text,@"(?i)\b[0-9a-f]{64}\b","[redacted hex]",RegexOptions.CultureInvariant);
        text=new string(text.Where(c=>!char.IsControl(c)||c is '\n' or '\r' or '\t').ToArray());
        if(text.Length<=limit)return text;
        int half=limit/2;
        return text[..half]+"\n[diagnostics truncated]\n"+text[^half..];
    }
    internal static string Summary(Exception e)=>Clean(e.GetType().Name+": "+e.Message.Split('\n','\r')[0],400);
    internal void Error(string stage,Exception e)=>Write(stage,e.ToString(),16000);
    internal void Write(string stage,string detail,int limit=4096)
    {
        lock(gate){
            try{
                string dir=Path.GetDirectoryName(path)!;
                PoeticProvider.EnsurePrivate(Path.GetDirectoryName(dir)!);
                PoeticProvider.EnsurePrivate(dir);
                byte[] data=Encoding.UTF8.GetBytes(DateTimeOffset.UtcNow.ToString("O")+" ["+stage+"] "+
                    Clean(detail,limit)+Environment.NewLine);
                if(File.Exists(path)&&new FileInfo(path).Length+data.Length>Limit)
                    File.Move(path,path+".previous",true);
                using var stream=new FileStream(path,FileMode.Append,FileAccess.Write,FileShare.Read);
                if(!OperatingSystem.IsWindows())File.SetUnixFileMode(path,UnixFileMode.UserRead|UnixFileMode.UserWrite);
                stream.Write(data);stream.Flush();
            }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or InvalidOperationException){
                Console.Error.WriteLine("Development diagnostics unavailable: "+e.GetType().Name);
            }
        }
    }
    internal string Read()
    {
        lock(gate){
            if(!File.Exists(path))return "No diagnostics were captured for this run. Resume or start a new run with the updated host.";
            using var stream=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
            if(stream.Length>Limit)stream.Seek(-Limit,SeekOrigin.End);
            using var reader=new StreamReader(stream,Encoding.UTF8);
            var buffer=new char[Limit];int count=reader.ReadBlock(buffer,0,buffer.Length);
            return new string(buffer,0,count);
        }
    }
}
