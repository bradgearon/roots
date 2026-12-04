using Wds.Roots.Api.Lotus;

internal static class CognitiveKvChecks
{
    static void Check(bool condition,string reason){if(!condition)throw new Exception("Cognitive KV: "+reason);}
    internal static async Task Run()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-cognitive-kv-"+Guid.NewGuid().ToString("N"));
        string owner=new('a',64),profile=new('b',64);
        try{
            Directory.CreateDirectory(root);
            var journal=new CognitiveLotusStore(Path.Combine(root,"journal"),owner);
            var created=journal.Create(new(Guid.NewGuid(),"Five words","Choose five cool words."));
            var first=journal.StartNext()!;
            string address=created.Info.Address;
            string slot=Path.Combine(root,"state-1.bin");
            int[] tokens=Enumerable.Range(1,35).ToArray();
            using(var w=new BinaryWriter(File.Create(slot))){
                w.Write(0x67677371u);w.Write(4u);w.Write((uint)(tokens.Length+4));
                w.Write(-1);w.Write(1u);w.Write((uint)tokens.Length);
                foreach(int t in tokens)w.Write(t);
                w.Write(0u);w.Write(new byte[256]);
            }
            var index=await PoeticCache.IndexAsync(slot,Guid.NewGuid(),1,tokens.Length,PoeticCache.EmptyDigest,default);
            Directory.CreateDirectory(PoeticValuePages.DirectoryFor(slot));
            for(int p=0;p<3;p++)
                await File.WriteAllBytesAsync(Path.Combine(PoeticValuePages.DirectoryFor(slot),$"p-0-{p}.bin"),new byte[p==2?12:64]);
            var pages=await PoeticValuePages.IndexAsync(index,default);
            // Native runtime metadata must not travel into a later process.
            File.WriteAllText(Path.Combine(PoeticValuePages.DirectoryFor(slot),"gpu-layer-0.meta"),"not portable");
            string path=Path.Combine(root,"kv");var cache=new CognitiveKvStore(path);
            journal.Record(first,"Output",owner,"Aster, ember, zephyr, aurora, onyx.");
            var published=await cache.PublishAsync(first,profile,index,pages,default);
            Check(published.WrittenBytes+published.ReusedBytes==published.Bytes&&published.ReusedBytes>=64,
                "Identical numerical pages within one checkpoint share one blob.");
            var repeated=await cache.PublishAsync(first,profile,index,pages,default);
            Check(repeated.WrittenBytes==0&&repeated.ReusedBytes==repeated.Bytes,"Unchanged checkpoint writes no numerical bytes.");
            Check(Directory.GetFiles(path,"rev-*.json",SearchOption.AllDirectories).Length==2,"Revisions retain immutable manifests.");
            string firstBlob=Directory.GetFiles(path,pages.Pages[0].Hash+"-"+pages.Pages[0].Bytes+".blob",SearchOption.AllDirectories).Single();
            var firstWrite=File.GetLastWriteTimeUtc(firstBlob);
            journal.Record(first,"Cache",owner,"Retained numerical state.");
            Check(journal.Open(new(address),owner).Summary.Status=="Ready","Cache event does not reopen finished work.");
            journal.Instruct(new(address,Guid.NewGuid(),"Give five more."),owner);
            var next=journal.StartNext()!;
            Check(new CognitiveContext(next).Build().StartsWith(new CognitiveContext(first).Build(),StringComparison.Ordinal),
                "Stable journal prefix survives a sequential instruction.");
            string scratch=Path.Combine(root,"restore","state-1.bin");Directory.CreateDirectory(Path.GetDirectoryName(scratch)!);
            int[] extended=[..tokens,100,101,102];
            Check((await new CognitiveKvStore(path).TryStageAsync(next,new string('c',64),Guid.NewGuid(),extended,scratch,default)).Index==null,
                "Different model profile misses.");
            Check((await cache.TryStageAsync(next,profile,Guid.NewGuid(),[99,..extended],scratch,default)).Index==null,
                "Changed tokens miss.");
            Check((await cache.TryStageAsync(next with{History=[]},profile,Guid.NewGuid(),extended,scratch,default)).Index==null,
                "Checkpoint without accepted history misses.");
            Guid run=Guid.NewGuid();
            var restored=await new CognitiveKvStore(path).TryStageAsync(next,profile,run,extended,scratch,default);
            Check(restored.Index?.Manifest.Run==run&&restored.Index.Manifest.Parent==PoeticCache.EmptyDigest&&restored.Tokens==35,
                "Durable numeric state restored into new run.");
            Check(PoeticCache.ReadSlotTokens(scratch).SequenceEqual(tokens),"Exact original token prefix.");
            Check(Directory.GetFiles(PoeticValuePages.DirectoryFor(scratch)).Length==3,"Runtime metadata excluded.");
            File.Delete(scratch);Directory.Delete(PoeticValuePages.DirectoryFor(scratch),true);
            // Append three tokens. The old full numerical pages stay
            // untouched; only the tail page and changed core are new.
            string nextSlot=Path.Combine(root,"state-2.bin");
            using(var w=new BinaryWriter(File.Create(nextSlot))){
                w.Write(0x67677371u);w.Write(4u);w.Write((uint)(extended.Length+4));
                w.Write(-1);w.Write(1u);w.Write((uint)extended.Length);
                foreach(int t in extended)w.Write(t);
                w.Write(0u);w.Write(new byte[256]);
            }
            var nextIndex=await PoeticCache.IndexAsync(nextSlot,run,2,extended.Length,index.Manifest.Digest,default);
            Directory.CreateDirectory(PoeticValuePages.DirectoryFor(nextSlot));
            for(int p=0;p<3;p++)
                await File.WriteAllBytesAsync(Path.Combine(PoeticValuePages.DirectoryFor(nextSlot),$"p-0-{p}.bin"),new byte[p==2?24:64]);
            var nextPages=await PoeticValuePages.IndexAsync(nextIndex,default);
            journal.Record(next,"Output",owner,"Five more words.");
            var delta=await cache.PublishAsync(next,profile,nextIndex,nextPages,default);
            Check(delta.WrittenBytes==nextIndex.Manifest.Bytes+24&&delta.ReusedBytes==128&&delta.ReusedBlobs==2,
                "Only changed core and tail page written; unchanged pages referenced.");
            Check(File.GetLastWriteTimeUtc(firstBlob)==firstWrite,"Reused page never rewritten.");
            journal.Instruct(new(address,Guid.NewGuid(),"Recall the first list."),owner);
            var third=journal.StartNext()!;
            var nextRestored=await cache.TryStageAsync(third,profile,Guid.NewGuid(),[..extended,103],scratch,default);
            Check(nextRestored.Tokens==extended.Length&&PoeticCache.ReadSlotTokens(scratch).SequenceEqual(extended),
                "New revision reconstructs from shared blobs.");
            File.Delete(scratch);Directory.Delete(PoeticValuePages.DirectoryFor(scratch),true);
            File.WriteAllBytes(firstBlob,Enumerable.Repeat((byte)1,64).ToArray());
            var corrupt=await cache.TryStageAsync(third,profile,Guid.NewGuid(),[..extended,103],scratch,default);
            Check(corrupt.Index==null&&!File.Exists(scratch)&&!Directory.Exists(PoeticValuePages.DirectoryFor(scratch)),
                "Tampered page rejected and partial scratch removed.");
            cache.Discard(address);
            Check(journal.Open(new(address),owner).Summary.Pending==1,"Cache discard preserves journal.");
            Console.WriteLine("Cross-turn KV persistence, stable prefixes, isolation, restart and corruption checks passed.");
        }finally{if(Directory.Exists(root))Directory.Delete(root,true);}
    }
}
