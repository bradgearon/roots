using System.Diagnostics;
using System.Globalization;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host.Runtime;

// One Roots-owned resident model, not a separately provisioned llama-server.
// The current serve command owns the HTTP adapter and the native RAX model worker.
internal static class RootsServeProcess
{

    internal static ProcessStartInfo StartInfo(string executable,string repository,string model,int port,int context,
        string promptMode,string? alias=null,string? key=null)
    {
        if(!RootsRuntimeExecutable.IsRoots(executable)||!File.Exists(executable))
            throw new FileNotFoundException("Roots runtime executable missing.",executable);
        if(!File.Exists(model))throw new FileNotFoundException("Local model missing.",model);
        var start=new ProcessStartInfo(executable){WorkingDirectory=repository};
        foreach(string argument in new[]{"serve","--model",model,"--port",port.ToString(CultureInfo.InvariantCulture),
            "--context",context.ToString(CultureInfo.InvariantCulture),"--prompt-mode",promptMode,
            "--gpu-layers","99","--elastic-kv","--verbose","--auth",key==null?"none":"key"})
            start.ArgumentList.Add(argument);
        start.Environment["PYTHONUNBUFFERED"]="1";
        start.Environment["ROOTS_NO_PROGRESS"]="1";
        start.Environment.Remove("ROOTS_RESIDENT_API_KEY");
        start.Environment.Remove("ROOTS_MODEL_ALIAS");
        if(key!=null)start.Environment["ROOTS_RESIDENT_API_KEY"]=key;
        if(alias!=null)start.Environment["ROOTS_MODEL_ALIAS"]=alias;
        return start;
    }

}
