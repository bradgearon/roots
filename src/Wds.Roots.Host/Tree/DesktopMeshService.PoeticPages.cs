// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Security;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    const string PoeticPageWant="poetic.value.want.v1";
    sealed class ValuePageSource(PoeticIndex core,PoeticValueManifest manifest,int inventoryWire)
    {
        readonly Dictionary<(int,int),PoeticValuePage> pages=manifest.Pages.ToDictionary(p=>(p.Layer,p.Page));
        readonly HashSet<(int,int)> sent=new();
        internal string Digest {get;}=PoeticValuePages.ManifestDigest(manifest,core.Manifest);
        internal int Sent=>sent.Count;
        internal long SentBytes {get;private set;}
        internal long WireBytes {get;private set;}=inventoryWire;
        internal async Task ServeAsync(JsonObject request,PoeticWire wire,CancellationToken ct)
        {
            CheckPoetic(request,PoeticPageWant,manifest.Run);
            var key=(N(request,"layer"),N(request,"page"));
            if(N(request,"revision")!=manifest.Revision||S(request,"inventory")!=Digest||
                !pages.TryGetValue(key,out var page)||S(request,"hash")!=page.Hash||!sent.Add(key))
                throw new InvalidDataException("Unadvertised or repeated V page request.");
            string path=PoeticValuePages.PathFor(core.FilePath,page);
            if(new FileInfo(path).Length!=page.Bytes)throw new InvalidDataException("V page source changed.");
            var bytes=await File.ReadAllBytesAsync(path,ct);
            var f=PoeticValuePages.EncodePage(manifest,page,bytes);
            await wire.Write(f,ct);
            SentBytes+=bytes.Length;WireBytes+=f.Length+4;
        }
        internal PoeticPageStats Verify(JsonObject message)
        {
            var stats=message["page_stats"]?.Deserialize<PoeticPageStats>(WireOptions);
            if(S(message,"pages_digest")!=Digest||stats==null||stats.Revision!=manifest.Revision||
                stats.InventoryPages!=manifest.Pages.Length||stats.InventoryBytes!=manifest.Bytes||
                stats.RequestedPages!=Sent||stats.RequestedBytes!=SentBytes||stats.WireBytes!=WireBytes||
                stats.ReusedPages<0||stats.ReusedBytes<0||
                stats.ResidentPages!=stats.RequestedPages+stats.ReusedPages||
                stats.ResidentBytes!=stats.RequestedBytes+stats.ReusedBytes||
                stats.ResidentPages>stats.InventoryPages||stats.ResidentBytes>stats.InventoryBytes||
                stats.PrefetchPages<0||stats.PrefetchPages>stats.ResidentPages||stats.PrefetchBytes<0||stats.PrefetchBytes>stats.ResidentBytes||
                stats.RetainedPages<0||stats.RetainedPages>stats.ReusedPages||stats.RetainedBytes<0||stats.RetainedBytes>stats.ReusedBytes)
                throw new InvalidDataException("V page receipt mismatch.");
            return stats;
        }
    }
    static async Task<ValuePageSource> SendValueInventoryAsync(PoeticWire wire,PoeticIndex core,CancellationToken ct)
    {
        var manifest=await PoeticValuePages.IndexAsync(core,ct);
        byte[] bytes=PoeticValuePages.Encode(manifest,core.Manifest);
        await wire.Write(bytes,ct);return new(core,manifest,bytes.Length+4);
    }
    static async Task<JsonObject> ReadWithValuePagesAsync(SslStream tls,PoeticWire wire,ValuePageSource? source,CancellationToken ct)
    {
        while(true){
            var message=await ReadAsync(tls,ct);
            if(S(message,"op")!=PoeticPageWant)return message;
            if(source==null)throw new InvalidDataException("Unexpected V page request.");
            await source.ServeAsync(message,wire,ct);
        }
    }

    // One broker owns the wire at a time. The native engine never receives
    // credentials, peer addresses, or arbitrary host file paths from Axon.
    // Only a request for an advertised native filename is satisfied.
    sealed class ValuePageReceiver
    {
        readonly PoeticIndex core;
        readonly PoeticValueManifest manifest;
        readonly PoeticWire wire;
        readonly SslStream tls;
        readonly Dictionary<string,PoeticValuePage> names;
        readonly Dictionary<(string,int),string> cache;
        readonly HashSet<string> resident=new(StringComparer.Ordinal);
        readonly PoeticPageRetention? retention;
        readonly bool predictive;
        int requested,reused,prefetched,retained;
        long requestedBytes,reusedBytes,wireBytes,prefetchedBytes,retainedBytes;
        const int MaxPrefetch=64;
        internal string Digest {get;}
        string DirectoryPath=>PoeticValuePages.DirectoryFor(core.FilePath);

        ValuePageReceiver(PoeticIndex core,PoeticValueManifest manifest,PoeticWire wire,SslStream tls,
            ValuePageReceiver? prior,int inventoryWire,PoeticPageRetention? retention,bool predictive)
        {
            this.core=core;this.manifest=manifest;this.wire=wire;this.tls=tls;
            this.retention=retention;this.predictive=predictive;
            names=manifest.Pages.ToDictionary(p=>Path.ChangeExtension(p.Name,".req"),StringComparer.Ordinal);
            cache=prior==null?new():new(prior.cache);
            Digest=PoeticValuePages.ManifestDigest(manifest,core.Manifest);
            wireBytes=inventoryWire;
            PoeticProvider.EnsurePrivate(DirectoryPath);
        }
        internal static async Task<ValuePageReceiver> ReceiveAsync(PoeticWire wire,SslStream tls,PoeticIndex core,
            ValuePageReceiver? prior,CancellationToken ct,PoeticPageRetention? retention=null,bool predictive=false)
        {
            byte[] bytes=await wire.Read(PoeticValuePages.ManifestLimit,ct);
            var manifest=PoeticValuePages.Decode(bytes,core.Manifest);
            return new(core,manifest,wire,tls,prior,bytes.Length+4,retention,predictive);
        }
        internal PoeticPageStats Stats()=>new(manifest.Revision,manifest.Pages.Length,manifest.Bytes,requested,requestedBytes,
            reused,reusedBytes,requested+reused,requestedBytes+reusedBytes,wireBytes,prefetched,prefetchedBytes,retained,retainedBytes);
        internal void Attach(JsonObject o)
        {
            o["pages_digest"]=Digest;
            o["page_stats"]=JsonSerializer.SerializeToNode(Stats(),WireOptions);
        }
        async Task FetchAsync(PoeticValuePage p,CancellationToken ct,bool speculative=false)
        {
            if(resident.Contains(p.Name))return;
            string dest=PoeticValuePages.PathFor(core.FilePath,p);
            if(File.Exists(dest))throw new InvalidDataException("Unexpected unverified resident V page.");
            var key=(p.Hash,p.Bytes);
            byte[] data;
            if(cache.TryGetValue(key,out string? previous)){
                if(new FileInfo(previous).Length!=p.Bytes)throw new InvalidDataException("Retained V page changed.");
                data=PoeticValuePages.VerifyBytes(p,await File.ReadAllBytesAsync(previous,ct));
                reused++;reusedBytes+=data.Length;
            }else if(retention!=null&&await retention.TryReadAsync(p,ct) is {} stored){
                data=stored;reused++;reusedBytes+=data.Length;retained++;retainedBytes+=data.Length;
            }else{
                var req=PoeticMessage(PoeticPageWant,manifest.Run);
                req["revision"]=manifest.Revision;req["inventory"]=Digest;
                req["layer"]=p.Layer;req["page"]=p.Page;req["hash"]=p.Hash;
                await WriteAsync(tls,req,ct);
                var frame=await wire.Read(PoeticValuePages.DataLimit,ct);
                data=PoeticValuePages.DecodePage(manifest,p,frame);
                requested++;requestedBytes+=data.Length;wireBytes+=frame.Length+4;
                if(retention!=null)await retention.StoreAsync(p,data,ct);
            }
            string tmp=dest+".tmp";
            try{
                await File.WriteAllBytesAsync(tmp,data,ct);
                // The native reader can only see a fully verified page.
                File.Move(tmp,dest);
            }finally{if(File.Exists(tmp))File.Delete(tmp);}
            cache[key]=dest;resident.Add(p.Name);
            if(speculative){prefetched++;prefetchedBytes+=data.Length;}
        }
        internal async Task SeedAsync(CancellationToken ct)
        {
            // Protect the first and last visible pages on the original
            // background revision. Revision 2 can reuse identical pages,
            // but no unrelated run or peer can query this private cache.
            foreach(var group in manifest.Pages.GroupBy(p=>p.Layer)){
                await FetchAsync(group.First(),ct);
                if(group.Count()>1)await FetchAsync(group.Last(),ct);
            }
        }
        async Task BrokerAsync(CancellationToken ct,CancellationToken stop)
        {
            while(!stop.IsCancellationRequested){
                ct.ThrowIfCancellationRequested();bool hadWork=false;
                foreach(var file in Directory.EnumerateFiles(DirectoryPath,"*.req")){
                    if(stop.IsCancellationRequested)return;
                    ct.ThrowIfCancellationRequested();
                    if(!names.TryGetValue(Path.GetFileName(file),out var page)||new FileInfo(file).Length!=0)
                        throw new InvalidDataException("Invalid native V page fault.");
                    await FetchAsync(page,ct);File.Delete(file);hadWork=true;
                }
                // Speculation is bounded and lower priority. Handle at most
                // one predictive request before checking demand again.
                if(!hadWork&&predictive&&!stop.IsCancellationRequested){
                    var file=Directory.EnumerateFiles(DirectoryPath,"*.pre").FirstOrDefault();
                    if(file!=null){
                        if(!names.TryGetValue(Path.ChangeExtension(Path.GetFileName(file),".req"),out var page)||new FileInfo(file).Length!=0)
                            throw new InvalidDataException("Invalid predictive page fault.");
                        if(prefetched<MaxPrefetch)await FetchAsync(page,ct,speculative:true);
                        File.Delete(file);hadWork=true;
                    }
                }
                if(!hadWork)await Task.Delay(2,stop);
            }
        }
        internal async Task<T> WithBrokerAsync<T>(Func<Task<T>> operation,PoeticLease lease)
        {
            using var stop=CancellationTokenSource.CreateLinkedTokenSource(lease.Token);
            Task broker=BrokerAsync(lease.Token,stop.Token);
            Task<T> work=operation();
            try{
                if(await Task.WhenAny(work,broker)==broker){
                    lease.Stop.Cancel();
                    await broker;throw new IOException("V page broker ended early.");
                }
                return await work;
            }finally{
                // On normal completion finish the in-flight binary exchange
                // before writing a stage receipt; never cancel half a frame.
                stop.Cancel();
                try{await broker;}catch(OperationCanceledException) when(stop.IsCancellationRequested){}
                if(!work.IsCompleted){
                    lease.Stop.Cancel();try{await work;}catch{}
                }
            }
        }
    }
}
