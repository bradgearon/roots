// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.IO.Pipes;
using System.Text.Json;
using System.Threading.Channels;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Client;

namespace Wds.Roots.Host;

// One authenticated local controller per node. No remote listener or heartbeat.
internal sealed class AstroBrainEventServer:IAsyncDisposable
{
    readonly string name;
    readonly AstroBrainResidency manager;
    readonly Func<AstroBrainReport,AstroPressureReading> sample;
    readonly AstroLocalMonitor? monitor;
    readonly CancellationTokenSource stop;
    readonly Task worker;
    internal AstroBrainEventServer(string name,AstroBrainResidency manager,
        Func<AstroBrainReport,AstroPressureReading> sample,CancellationToken ct,AstroLocalMonitor? monitor=null)
    {
        this.name=name;this.manager=manager;this.sample=sample;this.monitor=monitor;
        stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        worker=Task.Run(RunAsync);
    }
    async Task RunAsync()
    {
        try{
            while(!stop.IsCancellationRequested){
                using var pipe=new NamedPipeServerStream(name,PipeDirection.InOut,1,PipeTransmissionMode.Byte,
                    PipeOptions.Asynchronous|PipeOptions.CurrentUserOnly);
                await pipe.WaitForConnectionAsync(stop.Token);
                try{await ServeAsync(pipe,stop.Token);}
                catch(OperationCanceledException) when(!stop.IsCancellationRequested){}
                catch(Exception e) when(e is IOException or JsonException or ArgumentException or InvalidOperationException)
                {Console.Error.WriteLine("Astro brain event channel ended: "+e.GetType().Name);}
            }
        }catch(OperationCanceledException) when(stop.IsCancellationRequested){}
        catch(Exception e) when(e is IOException or UnauthorizedAccessException)
        {Console.Error.WriteLine("Astro brain event listener unavailable: "+e.GetType().Name);}
    }
    async Task ServeAsync(Stream pipe,CancellationToken ct)
    {
        using var connection=CancellationTokenSource.CreateLinkedTokenSource(ct);
        var token=connection.Token;
        AstroBrainReport? initial;
        using(var hello=CancellationTokenSource.CreateLinkedTokenSource(token)){
            hello.CancelAfter(TimeSpan.FromSeconds(5));
            initial=await BrainPipeWire.ReadAsync<AstroBrainReport>(pipe,hello.Token);
        }
        if(initial==null)return;
        AstroBrainReport latest=initial;
        var signals=Channel.CreateBounded<byte>(new BoundedChannelOptions(1){
            SingleReader=true,FullMode=BoundedChannelFullMode.DropWrite});
        void Signal()=>signals.Writer.TryWrite(1);
        manager.WakeRequested+=Signal;
        if(monitor!=null)monitor.HardwareChanged+=Signal; // existing 10 s hardware fallback
        using var desktop=monitor!=null&&OperatingSystem.IsWindows()?new AstroDesktopEvents(Signal):null;
        async Task ReadReports()
        {
            try{
                while(true){
                    var next=await BrainPipeWire.ReadAsync<AstroBrainReport>(pipe,token);
                    if(next==null)return;
                    if(next.Session!=initial.Session)throw new InvalidDataException("Astro session mismatch.");
                    Volatile.Write(ref latest,next);Signal();
                }
            }finally{connection.Cancel();}
        }
        Task reader=ReadReports();
        try{
            AstroBrainDecision? last=null;AstroBrainReport? lastReport=null;
            while(!token.IsCancellationRequested){
                while(signals.Reader.TryRead(out _)){}
                var report=Volatile.Read(ref latest);
                var decision=manager.Exchange(report,sample(report));
                // Push only changes or a response to a new lifecycle report.
                if(last!=decision||lastReport!=report){
                    using var write=CancellationTokenSource.CreateLinkedTokenSource(token);
                    write.CancelAfter(TimeSpan.FromSeconds(3));
                    await BrainPipeWire.WriteAsync(pipe,decision,write.Token);
                    last=decision;lastReport=report;
                }
                if(report.State=="stopping")return;
                using var nextWake=CancellationTokenSource.CreateLinkedTokenSource(token);
                if(manager.NextDeadlineMilliseconds() is int milliseconds)nextWake.CancelAfter(milliseconds);
                try{await signals.Reader.ReadAsync(nextWake.Token);}
                catch(OperationCanceledException) when(!token.IsCancellationRequested){} // one-shot policy deadline
            }
        }
        catch(OperationCanceledException) when(connection.IsCancellationRequested){}
        finally{
            manager.WakeRequested-=Signal;
            if(monitor!=null)monitor.HardwareChanged-=Signal;
            manager.Disconnect(initial.Session);
            connection.Cancel();
            try{await reader;}catch(OperationCanceledException) when(connection.IsCancellationRequested){}
        }
    }
    public async ValueTask DisposeAsync(){stop.Cancel();try{await worker;}finally{stop.Dispose();}}
}
