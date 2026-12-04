// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.IO.Pipes;

namespace Wds.Roots.Client;

public sealed record RootsBrainReport(Guid Session,string State,int ModelMiB,int Pid=0,long Activation=0);
public sealed record RootsBrainDecision(string Action,string Reason,bool Prefetch);

// HTTP is retained only for a one-shot warm hint. Engine control uses a
// persistent current-user-only pipe, never periodic reports.
public sealed class RootsResidencyClient:IDisposable
{
    readonly HttpClient http;
    readonly Uri warm;
    readonly string pipeName;
    public RootsResidencyClient():this(RootsChatClient.ForLocalNode(),RootsChatClient.NewTransport()){}
    internal RootsResidencyClient(RootsChatClient node,HttpMessageHandler transport)
    {
        warm=new Uri(node.Endpoint,"../../astro/residency/warm");
        pipeName=BrainPipeWire.Name(node.Endpoint.Port);
        http=node.CreateScopedHttpClient(transport,r=>r.Method==HttpMethod.Post&&r.RequestUri?.AbsoluteUri==warm.AbsoluteUri);
        http.Timeout=TimeSpan.FromSeconds(3);
    }
    public async Task<RootsBrainChannel> ConnectAsync(CancellationToken ct)
    {
        var pipe=new NamedPipeClientStream(".",pipeName,PipeDirection.InOut,PipeOptions.Asynchronous|PipeOptions.CurrentUserOnly);
        try{await pipe.ConnectAsync(ct).ConfigureAwait(false);return new(pipe);}
        catch{pipe.Dispose();throw;}
    }
    public async Task WarmAsync(CancellationToken ct)
    {
        using var response=await http.PostAsync(warm,null,ct).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
    }
    public void Dispose()=>http.Dispose();
}
public sealed class RootsBrainChannel:IDisposable
{
    readonly Stream pipe;
    internal RootsBrainChannel(Stream pipe)=>this.pipe=pipe;
    public Task ReportAsync(RootsBrainReport report,CancellationToken ct)=>BrainPipeWire.WriteAsync(pipe,report,ct);
    public async Task<RootsBrainDecision> ReadDecisionAsync(CancellationToken ct)
    {
        var result=await BrainPipeWire.ReadAsync<RootsBrainDecision>(pipe,ct).ConfigureAwait(false);
        if(result==null)throw new EndOfStreamException("Astro controller disconnected.");
        if(result.Action is not ("load" or "unload" or "hold"))throw new InvalidDataException("Invalid Astro residency decision.");
        return result;
    }
    public void Dispose()=>pipe.Dispose();
}
