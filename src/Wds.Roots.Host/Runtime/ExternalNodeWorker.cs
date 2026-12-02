// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace Wds.Roots.Host.Runtime;

// Own the optional Kademlia router. Network peer liveness is libp2p's
// responsibility; the parent only supervises its own native process.
internal sealed class ExternalNodeWorker:IAsyncDisposable
{
    readonly string root,data,folder;
    readonly CancellationTokenSource stop;
    readonly Task worker;
    static readonly Regex Peer=new("^[A-Za-z0-9]{20,120}$",RegexOptions.CultureInvariant);
    internal const int Port=8240;
    static string? livePeer;
    internal ExternalNodeWorker(string root,string data,CancellationToken ct)
    {
        this.root=root;this.data=data;folder=Path.Combine(data,"external-node");
        Directory.CreateDirectory(folder);
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        worker=Task.Run(Run);
    }
    internal static string Helper(string root)=>Path.Combine(root,"native","whirlwind","target","release",
        OperatingSystem.IsWindows()?"roots-whirlwind.exe":"roots-whirlwind");
    static string Ready(string data)=>Path.Combine(data,"external-node","ready.txt");
    internal static string[] ConfiguredSeeds(string data)
    {
        try{
            string path=Path.Combine(data,"external-bootstrap.txt");
            if(!File.Exists(path)||new FileInfo(path).Length>4096)return [];
            return File.ReadLines(path).Select(s=>s.Trim()).Where(ValidAddress).Distinct().Take(8).ToArray();
        }catch(IOException){return [];}catch(UnauthorizedAccessException){return [];}
    }
    static bool ValidAddress(string text)=>text.Length is >10 and <=512&&text.StartsWith('/')&&
        text.All(c=>char.IsAsciiLetterOrDigit(c)||c is '/' or '.' or '_' or ':' or '-')&&
        Peer.IsMatch(text.Split('/').Last())&&text.Contains("/p2p/",StringComparison.Ordinal);
    internal static string[] Seeds(string data,bool includeLocal)
    {
        var list=ConfiguredSeeds(data).ToList();
        string? peer=Volatile.Read(ref livePeer);
        if(peer!=null&&Peer.IsMatch(peer)){
            if(includeLocal)list.Insert(0,$"/ip4/127.0.0.1/tcp/{Port}/p2p/{peer}");
            string? advertised=Environment.GetEnvironmentVariable("ROOTS_NODE_ADVERTISE");
            if(!string.IsNullOrWhiteSpace(advertised)&&ValidAddress(advertised+"/p2p/"+peer))
                list.Add(advertised+"/p2p/"+peer);
        }
        return list.Distinct().Take(8).ToArray();
    }
    void ClearReady(){Volatile.Write(ref livePeer,null);try{File.Delete(Ready(data));}catch(IOException){}catch(UnauthorizedAccessException){}}
    async Task Run()
    {
        var ct=stop.Token;int delay=5;
        ClearReady();
        try{
            while(!ct.IsCancellationRequested){
                if(!File.Exists(Helper(root))){Console.WriteLine("Roots node: build-whirlwind.cmd desktop is required.");return;}
                try{
                    string[] seeds=ConfiguredSeeds(data);
                    var start=new ProcessStartInfo(Helper(root)){WorkingDirectory=root};
                    foreach(var arg in new[]{"external-node",Path.Combine(folder,"identity.key"),Path.Combine(folder,"known-peers.txt")}.Concat(seeds))
                        start.ArgumentList.Add(arg);
                    start.Environment["ROOTS_EXTERNAL_LISTEN"]="/ip4/0.0.0.0/tcp/8240";
                    long last=Environment.TickCount64;
                    await using var child=ManagedModelProcess.Start(start,line=>{
                        if(line.StartsWith("[stdout] ROOTS_NODE_READY ",StringComparison.Ordinal)){
                            string peer=line["[stdout] ROOTS_NODE_READY ".Length..];
                            if(Peer.IsMatch(peer)){
                                Volatile.Write(ref livePeer,peer);
                                File.WriteAllText(Ready(data),peer);
                                Console.WriteLine($"Roots Kademlia node {peer}, TCP {Port}. Public reachability requires a reachable route.");
                            }
                            Interlocked.Exchange(ref last,Environment.TickCount64);
                        }else if(line.StartsWith("[stdout] ROOTS_NODE_STATUS ",StringComparison.Ordinal)){
                            Interlocked.Exchange(ref last,Environment.TickCount64);
                            if(line.Contains("listening=false",StringComparison.Ordinal))ClearReady();
                            else if(File.Exists(Ready(data)))File.SetLastWriteTimeUtc(Ready(data),DateTime.UtcNow);
                            Console.WriteLine(line["[stdout] ".Length..]);
                        }else if(line.StartsWith("[stdout] External DHT route:",StringComparison.Ordinal))
                            Console.WriteLine(line["[stdout] ".Length..]);
                    },"Roots Kademlia node");
                    long started=Environment.TickCount64;
                    while(!ct.IsCancellationRequested&&!child.HasExited&&
                        Environment.TickCount64-Interlocked.Read(ref last)<90_000&&ConfiguredSeeds(data).SequenceEqual(seeds))
                        await Task.WhenAny(child.ExitTask,Task.Delay(2000,ct));
                    delay=Environment.TickCount64-started>90_000?5:Math.Min(60,delay*2);
                }catch(Exception e) when(!ct.IsCancellationRequested){Console.Error.WriteLine("Roots node worker: "+e.GetType().Name);delay=Math.Min(60,delay*2);}
                finally{ClearReady();}
                await Task.Delay(TimeSpan.FromSeconds(delay),ct);
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        finally{ClearReady();}
    }
    public async ValueTask DisposeAsync(){stop.Cancel();try{await worker;}finally{stop.Dispose();}}
}
