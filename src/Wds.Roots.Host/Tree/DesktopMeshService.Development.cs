// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Development is initially an owner-local Lotus. Reuse the native slot
// lease, model mappings, Astro resource admission and opaque KV format.
// No workspace path or write grant crosses the remote cognitive endpoint.
internal sealed partial class DesktopMeshService
{
    string DevelopmentDirectory(Guid run)
    {
        if(run==Guid.Empty)throw new ArgumentException("Development run identity.");
        return Path.Combine(_directory,"Development",run.ToString("N"));
    }
    internal DevelopmentResult DevelopmentStatus(Guid run)
    {
        string path=Path.Combine(DevelopmentDirectory(run),"result.json");
        if(!File.Exists(path))throw new ArgumentException("Development run unavailable.");
        if(new FileInfo(path).Length>8*1024*1024)throw new InvalidDataException("Development journal limit.");
        var result=JsonSerializer.Deserialize<DevelopmentResult>(File.ReadAllText(path),
            new JsonSerializerOptions(JsonSerializerDefaults.Web))??throw new InvalidDataException("Development journal.");
        if(result.Run!=run)throw new InvalidDataException("Development run correlation.");
        lock(_gate)
            return result.Status=="Running"&&poeticActive?.Run!=run?
                result with{Status="Interrupted"}:result;
    }
    internal string DevelopmentWorkspacePath(Guid run)
    {
        _=DevelopmentStatus(run);
        return Path.Combine(DevelopmentDirectory(run),"workspace");
    }

    async Task<PoeticPrepared> PrepareDevelopmentModelAsync(IntelligenceMappings mappings,string need,CancellationToken ct)
    {
        var mapping=mappings.Resolve(need);
        if(mapping==null||mapping.Backend!=IntelligenceModelMapping.Native||string.IsNullOrWhiteSpace(mapping.ModelPath))
            throw new ArgumentException("Configure an explicit local model for "+need+".");
        // Numerical cache export is deliberately exact here. Do not
        // presume that Spark supports our experimental sparse KV formats.
        var selection=CognitiveNativeProvider.Resolve(mapping with{
            CacheMode=IntelligenceCacheLayout.Exact,QuestPages=0,RetainPages=false
        });
        if(selection.Settings==null)throw new IOException(selection.Block??"Development provider unavailable.");
        return await PoeticPrepared.PrepareAsync(selection.Settings,ct);
    }

    async Task<T> WithDevelopmentEngineAsync<T>(PoeticLease lease,PoeticPrepared provider,
        Func<PoeticBackend,CancellationToken,Task<T>> operation)
    {
        RequireCognitive(lease);
        var runtime=Volatile.Read(ref compute)??throw new IOException("Astro resource monitor unavailable.");
        var admission=runtime.InspectNative(provider.Gpu,provider.ModelBytes,paired:true);
        using var reservation=runtime.ReservePoetic(provider.Gpu,provider.ModelBytes,paired:true,gpuId:admission.GpuId)
            ??throw new IOException("Development model not admitted by Astro: "+admission.Capacity.Reason);
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(lease.Token);
        async Task MonitorAsync()
        {
            try{
                while(!stop.IsCancellationRequested){
                    RequireCognitive(lease);
                    if(!ReferenceEquals(Volatile.Read(ref compute),runtime)||
                        !runtime.MayContinuePoetic(provider.Gpu,paired:true,gpuId:admission.GpuId)){
                        stop.Cancel();break;
                    }
                    await Task.Delay(500,stop.Token);
                }
            }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        }
        Task watch=MonitorAsync();
        try{
            await using var engine=await PoeticBackend.StartAsync(provider,stop.Token,gpuId:admission.GpuId);
            return await operation(engine,stop.Token);
        }finally{stop.Cancel();await watch;}
    }

    static DevelopmentRunner.Generate DevelopmentGenerator(PoeticBackend engine)=>async (prompt,limit,ct)=>{
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(TimeSpan.FromSeconds(90));
        var tokens=await engine.TemplateAsync([new("user",prompt)],deadline.Token,cognitive:true);
        int allowed=Math.Min(limit,PoeticBackend.CognitiveGenerationBudget(tokens.Length));
        if(allowed<128)throw new InvalidDataException("Development action context exhausted.");
        return await engine.CompleteAsync(tokens,allowed,deadline.Token,temperature:0.15);
    };

    // Save only the actually common token prefix, never the chat template's
    // operation-specific suffix. The durable textual understanding survives
    // even if the configured engine cannot export a compatible slot.
    static async Task<(PoeticCheckpoint Manifest,int[] Tokens)> SaveUnderstandingAsync(
        PoeticBackend engine,DevelopmentRunner runner,Guid run,string destination,CancellationToken ct)
    {
        var a=await engine.TemplateAsync([new("user",runner.SharedPrefix+"A")],ct,cognitive:true);
        var b=await engine.TemplateAsync([new("user",runner.SharedPrefix+"Z")],ct,cognitive:true);
        int n=0;while(n<Math.Min(a.Length,b.Length)&&a[n]==b[n])n++;
        if(n<16)throw new InvalidDataException("No useful common understanding prefix.");
        int[] prefix=a[..n];
        var prefill=await engine.CompleteAsync(prefix,0,ct,temperature:0);
        var index=await engine.SaveAsync(run,1,prefix,PoeticCache.EmptyDigest,ct);
        File.Copy(index.FilePath,destination,false);
        var verified=await PoeticCache.IndexAsync(destination,run,1,prefix.Length,PoeticCache.EmptyDigest,ct);
        if(verified.Manifest.Digest!=index.Manifest.Digest)throw new IOException("Understanding checkpoint copy changed.");
        runner.Checkpoint(index.Manifest.Digest,prefix.Length,index.Manifest.Bytes,prefill.Metrics);
        return(index.Manifest,prefix);
    }
    static async Task<PoeticIndex> ImportUnderstandingAsync(PoeticBackend engine,
        PoeticCheckpoint expected,int[] tokens,string source,CancellationToken ct)
    {
        var destination=engine.FileFor(expected.Revision);
        File.Copy(source,destination,false);
        var index=await PoeticCache.IndexAsync(destination,expected.Run,expected.Revision,
            expected.Tokens,expected.Parent,ct);
        if(index.Manifest.Digest!=expected.Digest||index.Manifest.Bytes!=expected.Bytes||
            !PoeticCache.ReadSlotTokens(destination).SequenceEqual(tokens))
            throw new InvalidDataException("Development checkpoint correlation failed.");
        return index;
    }

    internal async Task<DevelopmentResult> RunDevelopmentAsync(DevelopmentRequest request,CancellationToken caller)
    {
        request.Validate();
        var knowledgePeers=request.KnowledgePeers??[];
        foreach(string peer in knowledgePeers)if(!PrivateAllowed(peer))
            throw new ArgumentException("Select only currently bound private knowledge peers.");
        var validationProfile=request.ValidationProfile==null?null:
            DevelopmentContainerValidator.Load(Path.Combine(_directory,"development-validation.json"),request.ValidationProfile);
        var mappings=GetIntelligenceMappings();
        var spark=await PrepareDevelopmentModelAsync(mappings,IntelligenceNeeds.DevelopmentSpark,caller);
        var selector=await PrepareDevelopmentModelAsync(mappings,IntelligenceNeeds.DevelopmentSelector,caller);
        if(string.Equals(spark.Settings.ModelPath,selector.Settings.ModelPath,StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Select distinct Spark and FunctionGemma model files.");
        PoeticLease lease;
        lock(_gate){
            if(_lifetime.IsCancellationRequested||residentCognitiveRunning||poeticPreparing||poeticActive!=null)
                throw new InvalidOperationException("The native intelligence slot is busy.");
            var stop=CancellationTokenSource.CreateLinkedTokenSource(caller,_lifetime.Token);
            stop.CancelAfter(TimeSpan.FromMinutes(15));
            lease=new PoeticLease(spark,request.Run,_identity.Pin,false,null,null,stop);
            poeticActive=lease;
        }
        DevelopmentRunner? runner=null;
        string? checkpoint=null;
        Task watch=WatchCognitiveAsync(lease);
        try{
            string directory=DevelopmentDirectory(request.Run);
            if(Directory.Exists(directory))throw new IOException("Run identity already exists; select a new one.");
            PoeticProvider.EnsurePrivate(directory);
            var workspace=new DevelopmentWorkspace(request.Workspace,directory,request.Scope,lease.Token);
            using var docs=new DevelopmentDocumentation(request.Documentation??[],request.DiscoverDocumentation);
            IDevelopmentValidator? validation=validationProfile==null?null:
                new DevelopmentContainerValidator(request.ValidationProfile!,validationProfile,workspace,directory);
            runner=new DevelopmentRunner(request,workspace,docs,Path.Combine(directory,"result.json"),validation,
                (topic,ct)=>ScopedKnowledgeAsync(topic,knowledgePeers,ct));
            checkpoint=Path.Combine(directory,"understanding.bin");
            (PoeticCheckpoint Manifest,int[] Tokens)? retained=null;

            // First Spark session performs the single understanding stage.
            await WithDevelopmentEngineAsync(lease,spark,async (engine,ct)=>{
                await runner.ExecuteAsync(DevelopmentOperations.Understand,DevelopmentGenerator(engine),ct);
                try{retained=await SaveUnderstandingAsync(engine,runner,request.Run,checkpoint,ct);}
                catch(Exception e) when(e is IOException or InvalidDataException or InvalidOperationException or
                    System.Net.Http.HttpRequestException or JsonException or KeyNotFoundException){
                    if(File.Exists(checkpoint))File.Delete(checkpoint);
                    runner.Record("context","CheckpointUnavailable","Rebuild from durable understanding: "+e.GetType().Name);
                }
                return true;
            });

            // Switch to FunctionGemma on the same exclusive slot. No
            // weights, KV bytes or file-system tools are sent to it.
            string[] selected=await WithDevelopmentEngineAsync(lease,selector,(engine,ct)=>
                engine.SelectDevelopmentAsync(request.Objective,runner.Understanding,request.Implement,ct));
            runner.SetPlan(selected);

            // Return to the exact same Spark deployment. Restore the
            // numerical prefix when supported; subsequent calls use the
            // same prefix and native cache_prompt reuse.
            await WithDevelopmentEngineAsync(lease,spark,async (engine,ct)=>{
                PoeticIndex? imported=null;
                if(retained is {} saved){
                    try{imported=await ImportUnderstandingAsync(engine,saved.Manifest,saved.Tokens,checkpoint,ct);}
                    catch(Exception e) when(e is IOException or InvalidDataException or InvalidOperationException){
                        runner.Record("context","RestoreUnavailable","Using retained text understanding: "+e.GetType().Name);
                    }
                }
                foreach(string operation in runner.Remaining){
                    ct.ThrowIfCancellationRequested();
                    if(imported!=null){
                        try{
                            await engine.ClearSlotAsync(ct);
                            int[] tokens=await engine.RestoreAsync(imported,ct);
                            if(retained==null||!tokens.SequenceEqual(retained.Value.Tokens))
                                throw new InvalidDataException("Restored understanding tokens differ.");
                            runner.Record(operation,"Restore","Restored the exact shared Spark prefix.");
                        }catch(Exception e) when(e is IOException or InvalidDataException or InvalidOperationException or
                            System.Net.Http.HttpRequestException or JsonException or KeyNotFoundException){
                            imported=null;
                            await engine.ClearSlotAsync(ct);
                            runner.Record(operation,"RestoreUnavailable","Using retained text understanding: "+e.GetType().Name);
                        }
                    }
                    await runner.ExecuteAsync(operation,DevelopmentGenerator(engine),ct);
                }
                return true;
            });
            runner.Finish("Completed",runner.CompletionDetail);
            return runner.Result();
        }catch(OperationCanceledException) when(runner!=null){
            runner.Finish("Interrupted","Run cancelled or its time/resource budget expired. Staged files retained.");
            return runner.Result();
        }catch(Exception e) when(runner!=null&&e is not OutOfMemoryException){
            runner.Finish("Failed","Stopped: "+e.GetType().Name+". Staged files retained; source untouched.");
            return runner.Result();
        }finally{
            try{
                if(checkpoint!=null&&File.Exists(checkpoint)){
                    try{File.Delete(checkpoint);}
                    catch(IOException){Console.Error.WriteLine("Development checkpoint cleanup incomplete.");}
                    catch(UnauthorizedAccessException){Console.Error.WriteLine("Development checkpoint cleanup incomplete.");}
                }
            }finally{await FinishPoeticAsync(lease,watch);}
        }
    }
}
