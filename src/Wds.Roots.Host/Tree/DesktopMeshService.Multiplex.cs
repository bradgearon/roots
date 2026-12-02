// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Net.Security;
using System.Threading.Channels;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    // Existing length-prefixed binary records, abstracted so legacy single
    // attempts and persistent multiplexed attempts use identical validators.
    sealed record WorkWire(Func<int,CancellationToken,Task<byte[]>> Read,
        Func<byte[],CancellationToken,Task> Write);
    static WorkWire DirectWire(SslStream tls)=>new((max,ct)=>ReadBinaryAsync(tls,max,ct),
        (bytes,ct)=>WriteBinaryAsync(tls,bytes,ct));

    sealed class LotusMux: IAsyncDisposable
    {
        readonly SslStream tls;
        readonly CancellationTokenSource stop;
        readonly SemaphoreSlim send=new(1,1);
        readonly ConcurrentDictionary<Guid,Lane> lanes=new();
        readonly ConcurrentDictionary<Guid,Task> jobs=new();
        readonly Func<Lane,byte[],Task>? onOpen;
        readonly Func<byte[],Task> onControl;
        readonly bool server;
        Task? reader;
        int disposed;
        internal bool Alive=>!stop.IsCancellationRequested;
        internal CancellationToken Token=>stop.Token;
        internal Task Completion=>reader??Task.CompletedTask;
        internal LotusMux(SslStream tls,CancellationToken ct,bool server,Func<byte[],Task> control,Func<Lane,byte[],Task>? open=null)
        {this.tls=tls;stop=CancellationTokenSource.CreateLinkedTokenSource(ct);this.server=server;onControl=control;onOpen=open;}
        internal void Start()=>reader=Task.Run(ReadLoop);
        internal async Task Send(Guid id,LotusStreamKind kind,byte[] bytes,CancellationToken ct)
        {
            // Never abandon a half-written frame on a shared TLS stream.
            await send.WaitAsync(ct);
            try{
                // A cancelled lane waiting for the shared writer must not
                // disconnect unrelated lanes. Only an interrupted actual
                // frame write is fatal to stream framing.
                ct.ThrowIfCancellationRequested();
                byte[] frame=LotusStreamFrame.Encode(id,kind,bytes);
                using var deadline=Deadline(stop.Token,3000);
                try{await WriteBinaryAsync(tls,frame,deadline.Token);}
                catch{Abort();throw;}
            }
            finally{send.Release();}
        }
        internal Task Control(byte[] bytes,CancellationToken ct)=>Send(Guid.Empty,LotusStreamKind.Control,bytes,ct);
        internal void Abort()
        {try{stop.Cancel();}catch(ObjectDisposedException){}try{tls.Dispose();}catch{}}
        internal Lane Open(Guid id)
        {
            if(server||id==Guid.Empty||!Alive||lanes.Count>=2)throw new IOException("No warm stream slot.");
            var lane=new Lane(this,id,false);
            if(!lanes.TryAdd(id,lane)){lane.Dispose();throw new IOException("Duplicate stream request.");}
            return lane;
        }
        async Task ReadLoop()
        {
            try{
                while(!stop.IsCancellationRequested){
                    using var idle=Deadline(stop.Token,40_000);
                    var m=LotusStreamFrame.Read(await ReadBinaryAsync(tls,LotusStreamFrame.MaxBytes,idle.Token));
                    if(m.Kind==LotusStreamKind.Control){await onControl(m.Payload);continue;}
                    if(m.Kind==LotusStreamKind.Open){
                        if(!server||onOpen==null||lanes.ContainsKey(m.Request)||jobs.ContainsKey(m.Request))throw new InvalidDataException("Invalid stream open.");
                        if(lanes.Count>=2){await Send(m.Request,LotusStreamKind.End,[],stop.Token);continue;}
                        var lane=new Lane(this,m.Request,true);
                        if(!lanes.TryAdd(m.Request,lane)){lane.Dispose();throw new InvalidDataException("Duplicate stream ID.");}
                        var task=Task.Run(async()=>{
                            try{await onOpen(lane,m.Payload);}
                            catch(Exception e) when(e is not OutOfMemoryException){}
                            finally{
                                lanes.TryRemove(lane.Id,out _);lane.Dispose();
                                try{await Send(m.Request,LotusStreamKind.End,[],stop.Token);}catch{}
                            }
                        });
                        jobs[m.Request]=task;
                        _=task.ContinueWith(_=>jobs.TryRemove(m.Request,out var ignored),CancellationToken.None,
                            TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
                        continue;
                    }
                    if(!lanes.TryGetValue(m.Request,out var target))continue; // late frames after cancellation
                    if(m.Kind==LotusStreamKind.Data){
                        if(!target.Offer(m.Payload))throw new InvalidDataException("Stream lane overflow.");
                    }else if(m.Kind==LotusStreamKind.Cancel&&server)target.Cancel();
                    else if(m.Kind==LotusStreamKind.End&&!server)target.Complete();
                    else throw new InvalidDataException("Invalid stream direction.");
                }
            }catch(Exception e) when(e is not OutOfMemoryException){}
            finally{
                Abort();
                foreach(var lane in lanes.Values)lane.Cancel();
                await Task.WhenAll(jobs.Values.ToArray());
            }
        }
        internal sealed class Lane:IDisposable
        {
            readonly LotusMux mux;
            readonly bool server;
            readonly CancellationTokenSource stop;
            readonly Channel<byte[]> incoming=Channel.CreateBounded<byte[]>(new BoundedChannelOptions(6){SingleReader=true,SingleWriter=true});
            readonly TaskCompletionSource ended=new(TaskCreationOptions.RunContinuationsAsynchronously);
            int first,disposed;
            public Guid Id {get;}
            public CancellationToken Token=>stop.Token;
            internal Lane(LotusMux mux,Guid id,bool server){this.mux=mux;Id=id;this.server=server;stop=CancellationTokenSource.CreateLinkedTokenSource(mux.Token);}
            internal bool Offer(byte[] bytes)=>Volatile.Read(ref disposed)!=0||stop.IsCancellationRequested||incoming.Writer.TryWrite(bytes);
            internal void Complete(){incoming.Writer.TryComplete();ended.TrySetResult();}
            internal Task WaitEnd(CancellationToken ct)=>ended.Task.WaitAsync(ct);
            internal void Cancel(){try{stop.Cancel();}catch(ObjectDisposedException){}Complete();}
            internal async Task<byte[]> Read(int max,CancellationToken ct)
            {
                using var linked=CancellationTokenSource.CreateLinkedTokenSource(ct,Token);
                byte[] b;
                try{b=await incoming.Reader.ReadAsync(linked.Token);}
                catch(ChannelClosedException e){throw new IOException("Peer closed work lane.",e);}
                if(b.Length>max)throw new InvalidDataException("Work lane frame bounds.");return b;
            }
            internal Task Write(byte[] bytes,CancellationToken ct)=>mux.Send(Id,
                !server&&Interlocked.Exchange(ref first,1)==0?LotusStreamKind.Open:LotusStreamKind.Data,bytes,ct);
            internal WorkWire Wire=>new(Read,Write);
            internal async Task CancelRemote()
            {
                try{await mux.Send(Id,LotusStreamKind.Cancel,[],mux.Token);}catch{}
            }
            public void Dispose()
            {
                if(Interlocked.Exchange(ref disposed,1)!=0)return;
                mux.lanes.TryRemove(Id,out _);Cancel();stop.Dispose();
            }
        }
        public async ValueTask DisposeAsync()
        {
            if(Interlocked.Exchange(ref disposed,1)!=0)return;
            Abort();if(reader!=null)await reader;
            // Client lanes are owned by their outstanding callers. The
            // connection is closed; no new writes are permitted.
            foreach(var lane in lanes.Values)lane.Cancel();
            // The send gate/CTS are left for GC after outstanding callers
            // unwind, avoiding disposal races with pending writes.
        }
    }
}
