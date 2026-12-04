using System.IO.Pipes;
using System.Text.Json;
using System.Buffers.Binary;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class AstroEventPipeChecks
{
    static void Check(bool ok,string message){if(!ok)throw new Exception(message);}
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    static async Task Send(Stream s,AstroBrainReport report,CancellationToken ct){
        byte[] body=JsonSerializer.SerializeToUtf8Bytes(report,Json),prefix=new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(prefix,body.Length);
        await s.WriteAsync(prefix,ct);await s.WriteAsync(body,ct);
    }
    static async Task<AstroBrainDecision> Read(Stream s,CancellationToken ct){
        byte[] prefix=new byte[4];await s.ReadExactlyAsync(prefix,ct);
        byte[] body=new byte[BinaryPrimitives.ReadInt32LittleEndian(prefix)];
        await s.ReadExactlyAsync(body,ct);return JsonSerializer.Deserialize<AstroBrainDecision>(body,Json)!;
    }
    internal static async Task RunAsync()
    {
        string dir=Path.Combine(Path.GetTempPath(),"roots-event-pipe-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try{
            using var deadline=new CancellationTokenSource(TimeSpan.FromSeconds(10));
            var ct=deadline.Token;
            using var policy=new AstroBrainResidency(Path.Combine(dir,"policy.json"),ct);
            string name="roots-test-"+Guid.NewGuid().ToString("N");
            int samples=0;
            await using var server=new AstroBrainEventServer(name,policy,_=>{Interlocked.Increment(ref samples);return new(16000,32000,false,false,0);},ct);
            using var pipe=new NamedPipeClientStream(".",name,PipeDirection.InOut,PipeOptions.Asynchronous|PipeOptions.CurrentUserOnly);
            await pipe.ConnectAsync(ct);
            var report=new AstroBrainReport(Guid.NewGuid(),"unloaded",5000);
            await Send(pipe,report,ct);
            Check((await Read(pipe,ct)).Action=="unload","Enrollment starts idle.");
            int initial=Volatile.Read(ref samples);
            await Task.Delay(650,ct);
            Check(Volatile.Read(ref samples)==initial,"No periodic launcher heartbeat or evaluation.");
            var demand=policy.AcquireAsync(true,ct);
            Check((await Read(pipe,ct)).Action=="load","Demand pushes load without a new report.");
            await Send(pipe,report with{State="ready",Pid=42},ct);
            Check((await Read(pipe,ct)).Action=="load","Readiness lifecycle event.");
            using var lease=await demand??throw new Exception("Missing event-driven inference lease.");
            var disconnected=new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var registration=lease.Token.Register(()=>disconnected.TrySetResult(true));
            pipe.Dispose();
            await disconnected.Task.WaitAsync(ct);
            Check(lease.Token.IsCancellationRequested,"Pipe EOF revokes the active lease.");
            Console.WriteLine("Astro persistent pipe and demand wake checks passed.");
        }finally{Directory.Delete(dir,true);}
    }
}
