// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Threading.Channels;
using Wds.Roots.Api.Lotus;

internal static class PoeticCacheChecks
{
    static void Check(bool condition,string reason)
    {if(!condition)throw new Exception("Poetic checkpoint: "+reason);}
    static async Task Reject(Func<Task> f,string reason)
    {try{await f();}catch(InvalidDataException){return;}throw new Exception("Poetic accepted "+reason);}

    static (PoeticWire Sender,PoeticWire Receiver) Pair(Func<byte[],byte[]>? alter=null)
    {
        var a=Channel.CreateUnbounded<byte[]>();var b=Channel.CreateUnbounded<byte[]>();
        async Task<byte[]> Read(ChannelReader<byte[]> reader,int max,CancellationToken ct)
        {var v=await reader.ReadAsync(ct);if(v.Length>max)throw new InvalidDataException("Test frame bound.");return v;}
        return (new((max,ct)=>Read(b.Reader,max,ct),(frame,ct)=>a.Writer.WriteAsync(alter?.Invoke(frame.ToArray())??frame.ToArray(),ct).AsTask()),
            new((max,ct)=>Read(a.Reader,max,ct),(frame,ct)=>b.Writer.WriteAsync(frame.ToArray(),ct).AsTask()));
    }

    static async Task<(PoeticIndex Index,PoeticTransfer Transfer)> Exchange(PoeticIndex source,string dest,PoeticIndex? prior,
        CancellationToken ct)
    {
        var (sender,receiver)=Pair();
        var send=PoeticCache.SendAsync(sender,source,ct,prior);
        var receive=PoeticCache.ReceiveAsync(receiver,dest,source.Manifest.Run,source.Manifest.Revision,prior,ct);
        await Task.WhenAll(send,receive);
        var output=await receive;var report=await send;
        Check(report.PayloadBytes==output.Transfer.PayloadBytes&&report.FramedBytes==output.Transfer.FramedBytes&&
            report.SentBlocks==output.Transfer.SentBlocks&&report.ReusedBytes==output.Transfer.ReusedBytes&&
            report.CompressionSavedBytes==output.Transfer.CompressionSavedBytes,"both endpoints count actual framed bytes consistently");
        Check(File.ReadAllBytes(source.FilePath).SequenceEqual(File.ReadAllBytes(dest)),"exact reconstruction");
        return output;
    }
    public static async Task Run()
    {
        string dir=Path.Combine(Path.GetTempPath(),"roots-poetic-checks-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(45));var ct=timeout.Token;
        try{
            var run=Guid.NewGuid();var rng=new Random(6187);
            byte[] original=new byte[8*1024*1024];rng.NextBytes(original);
            byte[] next=new byte[original.Length+333333];
            original.CopyTo(next,0);rng.NextBytes(next.AsSpan(original.Length));
            // Change a small existing region as well as appending new state.
            rng.NextBytes(next.AsSpan(2*1024*1024,12345));
            string p1=Path.Combine(dir,"original.bin"),p2=Path.Combine(dir,"next.bin");
            await File.WriteAllBytesAsync(p1,original,ct);await File.WriteAllBytesAsync(p2,next,ct);
            var i1=await PoeticCache.IndexAsync(p1,run,1,512,PoeticCache.EmptyDigest,ct);
            var i2=await PoeticCache.IndexAsync(p2,run,2,700,i1.Manifest.Digest,ct);
            var decoded=PoeticCache.Decode(PoeticCache.Encode(i1.Manifest));
            Check(decoded.Digest==i1.Manifest.Digest&&decoded.Blocks.SequenceEqual(i1.Manifest.Blocks),"manifest round trip");
            var remote1=await Exchange(i1,Path.Combine(dir,"remote1.bin"),null,ct);
            var remote2=await Exchange(i2,Path.Combine(dir,"remote2.bin"),remote1.Index,ct);
            Check(remote2.Transfer.PayloadBytes<next.Length&&remote2.Transfer.ReusedBytes>original.Length/2,"substantial reuse on a synthetic small update");
            Check(remote2.Transfer.ReusedBytes+remote2.Transfer.PayloadBytes+remote2.Transfer.CompressionSavedBytes==next.Length,"exact payload/reuse accounting");
            Check(remote2.Transfer.CompressionSavedBytes>0,"actual changed-byte residual compression");
            await Reject(()=>Task.Run(()=>PoeticCache.Missing(i2.Manifest,i1.Manifest with{Run=Guid.NewGuid()})),"wrong run");
            await Reject(()=>Task.Run(()=>PoeticCache.Missing(i2.Manifest,i1.Manifest with{Digest=new string('a',64)})),"wrong parent");
            await Reject(()=>Task.Run(()=>PoeticCache.Validate(i2.Manifest with{Bytes=i2.Manifest.Bytes+1})),"wrong length");
            await Reject(()=>Task.Run(()=>PoeticCache.Validate(i2.Manifest with{Revision=3})),"unbounded revision");
            var corrupt=PoeticCache.Encode(i2.Manifest);corrupt[0]^=1;
            await Reject(()=>Task.Run(()=>PoeticCache.Decode(corrupt)),"invalid binary header");

            // Standalone compression also applies to the first checkpoint.
            string zero=Path.Combine(dir,"zero.bin");await File.WriteAllBytesAsync(zero,new byte[512*1024],ct);
            var iz=await PoeticCache.IndexAsync(zero,Guid.NewGuid(),1,1,PoeticCache.EmptyDigest,ct);
            var rz=await Exchange(iz,Path.Combine(dir,"remote-zero.bin"),null,ct);
            Check(rz.Transfer.CompressionSavedBytes>0&&rz.Transfer.PayloadBytes<4096,"compressed native-like zero blocks");

            // The scorer must never drop required context or destroy the source.
            var notes=PoeticContext.Parse("Required rule\n? red boat\n? blue sky");
            var initial=PoeticContext.Initial(notes,[0,9,1],50);
            Check(initial.Scored&&initial.ActiveText=="Required rule\nred boat"&&initial.FoldedCount==1,"model relevance and stable mandatory note");
            var later=PoeticContext.Reactivate(initial,[0,1,9]);
            Check(later.ReactivatedText(initial)=="blue sky"&&later.FoldedCount==0,"recovery on new query without changing prefix");
            Check(PoeticContext.Initial(notes,null,0).FoldedCount==0,"invalid scoring retains all notes");
            Check(PoeticContext.Reactivate(initial,null).FoldedCount==0,"invalid rescore recovers folded notes");
            Check(PoeticContext.Initial(notes,[0,9,1],100).FoldedCount==0,"exact baseline");
            Check(PoeticContext.ReadScores("[0,9,1]",3)!.SequenceEqual(new[]{0,9,1}),"strict relevance result");
            Check(PoeticContext.ReadScores("[0,10,1]",3)==null&&PoeticContext.ReadScores("[0]",3)==null,"invalid relevance result");
            
            // Tamper with a real block frame after the manifest negotiation.
            int writes=0;var pair=Pair(f=>{if(++writes==2)f[^1]^=1;return f;});
            string broken=Path.Combine(dir,"tampered.bin");
            using(var testStop=CancellationTokenSource.CreateLinkedTokenSource(ct)){
                var sending=PoeticCache.SendAsync(pair.Sender,i1,testStop.Token);
                try{
                    await Reject(async()=>{await PoeticCache.ReceiveAsync(pair.Receiver,broken,run,1,null,testStop.Token);},"tampered state");
                    Check(!File.Exists(broken),"partial tampered checkpoint deleted");
                }finally{testStop.Cancel();try{await sending;}catch(OperationCanceledException){}}
            }

            // Synthetic text-only native header fixture. This checks the
            // defensive parser, not real inference or llama.cpp serialization.
            string slot=Path.Combine(dir,"slot.bin");
            using(var w=new BinaryWriter(File.Create(slot))){
                w.Write(0x67677371u);w.Write(4u);w.Write(7u);
                w.Write(-1);w.Write(1u);w.Write(3u);w.Write(11);w.Write(22);w.Write(33);w.Write(0u);
                w.Write(new byte[64]);
            }
            Check(PoeticCache.ReadSlotTokens(slot).SequenceEqual(new[]{11,22,33}),"text-only slot header");
            using(var f=File.OpenWrite(slot)){f.Position=4;f.WriteByte(99);}
            await Reject(()=>Task.Run(()=>PoeticCache.ReadSlotTokens(slot)),"wrong slot version");
            Console.WriteLine($"Poetic synthetic checkpoint checks passed; second revision reused {remote2.Transfer.ReusedBytes:N0} of {next.Length:N0} bytes.");
        }finally{Directory.Delete(dir,true);}
    }
}
