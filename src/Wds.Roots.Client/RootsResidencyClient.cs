// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;

namespace Wds.Roots.Client;

// Separate capability-scoped local control plane. The launcher reports only
// its owned model's state; Astro selects load/hold/unload, never a command line.
public sealed record RootsBrainReport(Guid Session,string State,int ModelMiB,int Pid=0,long Activation=0);
public sealed record RootsBrainDecision(string Action,string Reason,bool Prefetch);
public sealed class RootsResidencyClient:IDisposable
{
    readonly HttpClient http;
    readonly Uri engine,warm;
    public RootsResidencyClient():this(RootsChatClient.ForLocalNode(),RootsChatClient.NewTransport()){}
    internal RootsResidencyClient(RootsChatClient node,HttpMessageHandler transport)
    {
        engine=new Uri(node.Endpoint,"../../astro/residency/engine");
        warm=new Uri(node.Endpoint,"../../astro/residency/warm");
        http=node.CreateScopedHttpClient(transport,r=>r.Method==HttpMethod.Post&&
            (r.RequestUri?.AbsoluteUri==engine.AbsoluteUri||r.RequestUri?.AbsoluteUri==warm.AbsoluteUri));
        http.Timeout=TimeSpan.FromSeconds(3);
    }
    public async Task<RootsBrainDecision> ExchangeAsync(RootsBrainReport report,CancellationToken ct)
    {
        using var response=await http.PostAsJsonAsync(engine,report,ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        var result=await response.Content.ReadFromJsonAsync<RootsBrainDecision>(cancellationToken:ct).ConfigureAwait(false);
        if(result==null||result.Action is not ("load" or "unload" or "hold"))
            throw new InvalidDataException("Invalid Astro residency decision.");
        return result;
    }
    public async Task WarmAsync(CancellationToken ct)
    {
        using var response=await http.PostAsync(warm,null,ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }
    public void Dispose()=>http.Dispose();
}
