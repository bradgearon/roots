// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Three actual private Mesh hosts, TLS/member proof and binary work protocol.
// The only substitutes are deterministic model outputs and hardware samples.
using System.Collections.Concurrent;
using System.Net;
using System.Security.Cryptography;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;
using Wds.Roots.Host;

internal static class DistributedLotusChecks
{
    static void Check(bool ok,string what){if(!ok)throw new Exception(what);}
    static async Task Until(Func<bool> condition,CancellationToken ct)
    {while(!condition())await Task.Delay(20,ct);}
    static long Now()=>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
    sealed class Provider(string name):ITranslationService
    {
        public ConcurrentDictionary<string,int> Calls {get;}=new();
        public ConcurrentDictionary<string,bool> Cancelled {get;}=new();
        public TaskCompletionSource Release {get;}=new(TaskCreationOptions.RunContinuationsAsynchronously);
        public async Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken ct)
        {
            Calls.AddOrUpdate(request.Text,1,(_,n)=>n+1);
            try{
                if(request.Text=="retry"&&name=="b")throw new IOException("Controlled provider loss.");
                if(request.Text.StartsWith("parallel",StringComparison.Ordinal))await Release.Task.WaitAsync(ct);
                if(request.Text=="revoked"||request.Text=="foreground")await Task.Delay(Timeout.Infinite,ct);
                return new(){Translation=name+":"+request.Text};
            }catch(OperationCanceledException){Cancelled[request.Text]=true;throw;}
        }
    }
    internal static async Task RunAsync()
    {
        using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(50));var ct=deadline.Token;
        string scratch=Path.Combine(Path.GetTempPath(),"roots-lotus-"+Guid.NewGuid().ToString("N"));
        var ports=new ConcurrentDictionary<string,int>(StringComparer.Ordinal);
        var network=new MeshNetworkProfile(IPAddress.Loopback,0,p=>new IPEndPoint(IPAddress.Loopback,ports[p.Pin]),
            (ip,local)=>IPAddress.IsLoopback(ip)&&(local==null||IPAddress.IsLoopback(local)));
        var profile=RandomNumberGenerator.GetBytes(32);
        var pa=new Provider("a");var pb=new Provider("b");var pc=new Provider("c");
        int busy=0;
        AstroComputeRuntime Runtime(Provider p,int decode)
        {
            var perf=new AstroPerformanceIndex();perf.Observe(new AstroTiming(1000,100,decode,1000),Now());
            return new(new LocalTranslationLotus(p,16,perf),profile,()=>new AstroResourceObservation(Now(),8192,12,false,null,null,
                ReferenceEquals(p,pb)&&Volatile.Read(ref busy)!=0?AstroForeground.Busy:AstroForeground.Clear),perf,ct);
        }
        var ra=Runtime(pa,1000);var rb=Runtime(pb,1000);var rc=Runtime(pc,20);
        try
        {
            await using var a=new DesktopMeshService(null!,Path.Combine(scratch,"a"),true,networkProfile:network);
            await using var b=new DesktopMeshService(null!,Path.Combine(scratch,"b"),true,networkProfile:network);
            await using var c=new DesktopMeshService(null!,Path.Combine(scratch,"c"),true,networkProfile:network);
            a.AttachCompute(ra);b.AttachCompute(rb);c.AttachCompute(rc);
            a.Enable(true);b.Enable(true);c.Enable(true);
            var ai=MeshInvitation.Parse(a.Invitations().Single());var bi=MeshInvitation.Parse(b.Invitations().Single());var ci=MeshInvitation.Parse(c.Invitations().Single());
            ports[ai.Pin]=a.ListenerPort;ports[bi.Pin]=b.ListenerPort;ports[ci.Pin]=c.ListenerPort;
            a.Bind(bi.Uri);a.Bind(ci.Uri);b.Bind(ai.Uri);c.Bind(ai.Uri);
            await Until(()=>a.FreshPresence(bi.Pin)!=null&&a.FreshPresence(ci.Pin)!=null,ct);
            LotusBatchRequest Request(string[] text,string[] peers,bool fallback=false)=>new(text,"ja","en",peers,64,25_000,fallback);
            b.SetComputePolicy(new AstroSharePolicy(Enabled:true));c.SetComputePolicy(new AstroSharePolicy(Enabled:true));
            var denied=await a.TranslateBatchAsync(Request(["not granted"],[bi.Pin]),ct);
            Check(denied.RemoteAccepted==0&&pb.Calls.IsEmpty,"Status/binding alone cannot grant compute.");
            var fallback=await a.TranslateBatchAsync(Request(["local fallback"],[bi.Pin],true),ct);
            Check(fallback.LocalAccepted==1&&fallback.Items[0].Translation=="a:local fallback"&&pb.Calls.IsEmpty,"Denied peer falls back without sending input.");

            b.SetComputeGrant(ai.Pin,true);c.SetComputeGrant(ai.Pin,true);
            var simultaneous=a.TranslateBatchAsync(Request(["parallel one","parallel two"],[bi.Pin,ci.Pin]),ct);
            await Until(()=>pb.Calls.Keys.Any(x=>x.StartsWith("parallel",StringComparison.Ordinal))&&pc.Calls.Keys.Any(x=>x.StartsWith("parallel",StringComparison.Ordinal)),ct);
            Check(rb.Local.Capacity.RemoteActive==1&&rc.Local.Capacity.RemoteActive==1,"Two actual remote providers hold independent shared operation slots.");
            pb.Release.TrySetResult();pc.Release.TrySetResult();
            var result=await simultaneous;
            Check(result.RemoteAccepted==2&&result.Items.Select(i=>i.Provider).Distinct().Count()==2&&
                result.Items[0].Translation!.EndsWith("parallel one")&&result.Items[1].Translation!.EndsWith("parallel two"),"Two-provider binary result order and acceptance.");
            await Until(()=>b.RetainedReceiptCount==1&&c.RetainedReceiptCount==1,ct);

            var retry=await a.TranslateBatchAsync(Request(["retry"],[bi.Pin,ci.Pin]),ct);
            Check(retry.RemoteAccepted==1&&retry.Items[0].Provider==ci.Pin&&retry.Items[0].Attempt==2&&
                retry.Items[0].Translation=="c:retry"&&pb.Calls.GetValueOrDefault("retry")==1&&pc.Calls.GetValueOrDefault("retry")==1,"Loss reassigns independent chunk with a new fence.");
            await Until(()=>c.RetainedReceiptCount==2,ct);
            Check(a.RetainedReceiptCount==3,"Exactly one signed receipt for each accepted remote result.");

            var revoked=a.TranslateBatchAsync(Request(["revoked"],[bi.Pin]),ct);
            await Until(()=>pb.Calls.ContainsKey("revoked"),ct);
            b.SetComputeGrant(ai.Pin,false);
            Check((await revoked).RemoteAccepted==0,"Revoked work cannot be accepted.");
            await Until(()=>pb.Cancelled.ContainsKey("revoked")&&rb.Local.Capacity.RemoteActive==0,ct);
            b.SetComputeGrant(ai.Pin,true);
            var foreground=a.TranslateBatchAsync(Request(["foreground"],[bi.Pin]),ct);
            await Until(()=>pb.Calls.ContainsKey("foreground"),ct);
            Volatile.Write(ref busy,1);
            Check((await foreground).RemoteAccepted==0,"Foreground work interrupts remote lease.");
            await Until(()=>pb.Cancelled.ContainsKey("foreground")&&rb.Local.Capacity.RemoteActive==0,ct);
            Check(a.RetainedReceiptCount==3,"No receipt for revoked or foreground-interrupted work.");
            Volatile.Write(ref busy,0);
            var serial=await a.TranslateBatchAsync(Request(["queued 1","queued 2","queued 3","queued 4","queued 5"],[bi.Pin]),ct);
            Check(serial.RemoteAccepted==5&&serial.Items.All(i=>i.Provider==bi.Pin&&i.Attempt==1),
                "A busy eligible peer receives all waiting independent chunks; receipt completion releases its slot.");
            Check(a.RetainedReceiptCount==8&&b.RetainedReceiptCount==6,"Ordered receipt acknowledgment and one receipt per queued result.");
            // The provider has given six operations, received none. A
            // reciprocal allowance of six is now exhausted. A contributes
            // one operation in the opposite direction to reopen one slot.
            b.SetComputePolicy(new AstroSharePolicy(Enabled:true,ReciprocalOnly:true,StarterOperations:6));
            var blocked=await a.TranslateBatchAsync(Request(["credit exhausted"],[bi.Pin]),ct);
            Check(blocked.RemoteAccepted==0&&!pb.Calls.ContainsKey("credit exhausted"),"Exhausted reciprocal allowance prevents dispatch.");
            a.SetComputePolicy(new AstroSharePolicy(Enabled:true));a.SetComputeGrant(bi.Pin,true);
            var give=await b.TranslateBatchAsync(Request(["reciprocal contribution"],[ai.Pin]),ct);
            Check(give.RemoteAccepted==1&&b.ContributionFor(ai.Pin).Received==1&&a.ContributionFor(bi.Pin).Provided==1,"Reciprocal contribution recorded on both sides.");
            var reopen=await a.TranslateBatchAsync(Request(["credit reopened"],[bi.Pin]),ct);
            Check(reopen.RemoteAccepted==1&&b.ContributionFor(ai.Pin).Provided==7&&b.ContributionFor(ai.Pin).Balance==-6,"One observed contribution reopens exactly one operation.");
            var denyAgain=await a.TranslateBatchAsync(Request(["credit exhausted again"],[bi.Pin]),ct);
            Check(denyAgain.RemoteAccepted==0&&!pb.Calls.ContainsKey("credit exhausted again"),"No overspending starter allowance.");
            Console.WriteLine("Three actual private TLS Mesh hosts: denied grants, independent distributed translation, binary leases, retry fences, receipts, revoke and foreground cancellation passed.");
        }
        finally{if(Directory.Exists(scratch))Directory.Delete(scratch,true);}
    }
}
