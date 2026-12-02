// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Security.Cryptography.X509Certificates;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Host.Runtime;

// One owned transport worker for the ordinary translation gateway. No
// externally exposed raw model, Tree, voice or administration endpoint.
// Existing allowlist plus pinned TLS/auth remain required.
internal sealed class TranslationWhirlwind:IAsyncDisposable
{
    readonly string root,secret;
    readonly X509Certificate2 certificate;
    readonly CancellationTokenSource stop;
    readonly string directory,recordPath;
    readonly ChildProcessJob children=ChildProcessJob.Create();
    readonly Task worker;
    TranslationWhirlwind(string root,string directory,string secret,X509Certificate2 certificate,CancellationToken ct)
    {
        this.root=root;this.directory=directory;this.secret=secret;this.certificate=certificate;
        recordPath=Path.Combine(directory,"translation-route.rbin");
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);worker=Task.Run(RunAsync);
    }
    internal static TranslationWhirlwind? Start(string root,string data,string secret,X509Certificate2 certificate,CancellationToken ct)
    {
        if(Environment.GetEnvironmentVariable("ROOTS_EXTERNAL_TRANSLATION_DISABLED")=="1")return null;
        // Existing external bootstrap configuration, not a new network.
        string helper=Helper(root);
        if(!File.Exists(helper)){Console.WriteLine("Whirlwind external translation unavailable: build-whirlwind.cmd desktop");return null;}
        string directory=Path.Combine(data,"intelligence","internal-mesh");
        Directory.CreateDirectory(directory);
        return new(root,directory,secret,certificate,ct);
    }
    static string Helper(string root)=>Path.Combine(root,"native","whirlwind","target","release",
        OperatingSystem.IsWindows()?"roots-whirlwind.exe":"roots-whirlwind");
    string Grants=>Path.Combine(directory,"allowed-devices.txt");
    string Bootstrap=>Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(directory)!)!,"external-bootstrap.txt");
    bool Configured()
    {
        try{return File.Exists(Grants)&&new FileInfo(Grants).Length<=65536&&File.ReadLines(Grants).Any(l=>
                l.StartsWith("iroh ",StringComparison.Ordinal)&&l.Length==69&&l[5..].All(Uri.IsHexDigit))&&
            File.Exists(Bootstrap)&&new FileInfo(Bootstrap).Length is >0 and <=4096&&File.ReadLines(Bootstrap).Any(l=>!string.IsNullOrWhiteSpace(l));}
        catch(IOException){return false;}catch(UnauthorizedAccessException){return false;}
    }
    async Task RunAsync()
    {
        var ct=stop.Token;bool reported=false;
        try{
            while(!ct.IsCancellationRequested){
                if(!Configured()){
                    if(!reported){Console.WriteLine("Whirlwind external translation: waiting for an allowed phone and existing External Mesh bootstrap configuration.");reported=true;}
                    await Task.Delay(5000,ct);continue;
                }
                reported=false;
                try{await RunChildAsync(ct);}
                catch(Exception e) when(!ct.IsCancellationRequested){Console.Error.WriteLine("Whirlwind translation unavailable: "+e.GetType().Name);}
                await Task.Delay(5000,ct);
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        finally{DeleteRecord();}
    }
    void DeleteRecord(){try{File.Delete(recordPath);}catch(IOException){}catch(UnauthorizedAccessException){}}
    async Task RunChildAsync(CancellationToken ct)
    {
        DeleteRecord();
        using var child=new Process{StartInfo=new ProcessStartInfo(Helper(root)){
            UseShellExecute=false,CreateNoWindow=true,RedirectStandardOutput=true,RedirectStandardError=true,
            WorkingDirectory=root}};
        foreach(var arg in new[]{"serve-translation",Path.Combine(directory,"translation.key"),Grants,recordPath,Bootstrap})
            child.StartInfo.ArgumentList.Add(arg);
        if(!child.Start())throw new IOException("Whirlwind failed to start.");
        using var lifetime=CancellationTokenSource.CreateLinkedTokenSource(ct);
        try{
            children.Attach(child);
            async Task Drain()
            {
                while(await child.StandardError.ReadLineAsync(lifetime.Token)!=null){} // no route or private identifiers in logs
            }
            async Task Read()
            {
                while(await child.StandardOutput.ReadLineAsync(lifetime.Token) is string line){
                    if(line.StartsWith("ROOTS_TRANSLATION_ROUTE ",StringComparison.Ordinal)&&line.Length<=640){
                        var parts=line.Split(' ');
                        if(parts.Length!=3||!Configured())continue;
                        var bytes=TranslationRouteRecord.Sign(secret,certificate,parts[1],parts[2],DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
                        string temp=recordPath+".new";
                        try{
                            using(var file=new FileStream(temp,FileMode.Create,FileAccess.Write,FileShare.None)){file.Write(bytes);file.Flush(true);}
                            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(temp,UnixFileMode.UserRead|UnixFileMode.UserWrite);
                            File.Move(temp,recordPath,true);
                        }finally{File.Delete(temp);}
                    }else if(line=="ROOTS_TRANSLATION_ROUTE_PUBLISHED")Console.WriteLine("Whirlwind external translation: signed desktop route published to Kademlia.");
                }
            }
            string bootstrap=File.ReadAllText(Bootstrap);
            async Task Watch(){while(Configured()&&File.ReadAllText(Bootstrap)==bootstrap)await Task.Delay(2000,lifetime.Token);}
            var read=Read();var drain=Drain();var watch=Watch();var exited=child.WaitForExitAsync(lifetime.Token);
            await Task.WhenAny(read,drain,watch,exited);
            lifetime.Cancel();
            try{if(!child.HasExited)child.Kill(true);}catch(InvalidOperationException){}
            try{await Task.WhenAll(read,drain,watch,exited);}catch(OperationCanceledException){}
        }finally{
            try{if(!child.HasExited){child.Kill(true);await child.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(2));}}catch{}
            DeleteRecord();
        }
    }
    public async ValueTask DisposeAsync(){stop.Cancel();try{await worker;}finally{children.Dispose();stop.Dispose();}}
}
