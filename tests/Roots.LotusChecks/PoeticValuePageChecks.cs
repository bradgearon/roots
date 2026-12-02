// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Lotus;

internal static class PoeticValuePageChecks
{
    static void Check(bool value,string reason)
    {if(!value)throw new Exception("Native V page: "+reason);}
    static void Reject(Action test,string reason)
    {try{test();}catch(InvalidDataException){return;}throw new Exception("Accepted "+reason);}

    internal static async Task Run()
    {
        string temp=Path.Combine(Path.GetTempPath(),"roots-v-pages-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try{
            string slot=Path.Combine(temp,"state-1.bin");
            await File.WriteAllBytesAsync(slot,new byte[65536]);
            var run=Guid.NewGuid();
            var core=await PoeticCache.IndexAsync(slot,run,1,35,PoeticCache.EmptyDigest,default);
            var dir=PoeticValuePages.DirectoryFor(slot);Directory.CreateDirectory(dir);
            byte[] first=Enumerable.Range(0,64).Select(i=>(byte)i).ToArray();
            for(int layer=0;layer<2;layer++){
                await File.WriteAllBytesAsync(Path.Combine(dir,$"p-{layer}-0.bin"),first);
                await File.WriteAllBytesAsync(Path.Combine(dir,$"p-{layer}-1.bin"),first.Reverse().ToArray());
                await File.WriteAllBytesAsync(Path.Combine(dir,$"p-{layer}-2.bin"),new byte[12]);
            }
            var m=await PoeticValuePages.IndexAsync(core,default);
            Check(m.Pages.Length==6&&m.Bytes==280,"native page inventory");
            var wire=PoeticValuePages.Encode(m,core.Manifest);
            var decoded=PoeticValuePages.Decode(wire,core.Manifest);
            Check(decoded.Pages.SequenceEqual(m.Pages)&&decoded.CoreDigest==core.Manifest.Digest,"inventory round trip");
            Check(PoeticValuePages.ManifestDigest(m,core.Manifest)==PoeticValuePages.ManifestDigest(decoded,core.Manifest),"manifest correlation");
            var p=m.Pages[0];var data=PoeticValuePages.EncodePage(m,p,first);
            Check(PoeticValuePages.DecodePage(m,p,data).SequenceEqual(first),"exact numerical bytes");
            data[^1]^=1;Reject(()=>PoeticValuePages.DecodePage(m,p,data),"corrupted numerical bytes");
            var fresh=PoeticValuePages.EncodePage(m,p,first);
            Reject(()=>PoeticValuePages.DecodePage(m with{Run=Guid.NewGuid()},p,fresh),"wrong run");
            Reject(()=>PoeticValuePages.DecodePage(m,m.Pages[3],fresh),"wrong layer");
            Reject(()=>PoeticValuePages.Validate(m with{Pages=m.Pages.Reverse().ToArray()},core.Manifest),"wrong order");
            Reject(()=>PoeticValuePages.Validate(m with{Pages=m.Pages[..^1]},core.Manifest),"missing page");
            Reject(()=>PoeticValuePages.Validate(m with{CoreDigest=new string('a',64)},core.Manifest),"wrong core");
            Check(m.Pages[0].Hash==m.Pages[3].Hash,"Lily recognizes identical content independently of address");
            string root=Path.Combine(temp,"retained");
            string profile=new string('a',64),peer=new string('b',64);
            var store=new PoeticPageRetention(root,profile,peer,256);
            Check(await store.TryReadAsync(p,default)==null,"fresh retained cache");
            await store.StoreAsync(p,first,default);
            var next=new PoeticPageRetention(root,profile,peer,256);
            Check((await next.TryReadAsync(p,default))!.SequenceEqual(first),"same authorized peer/profile reuse");
            Check(await new PoeticPageRetention(root,profile,new string('c',64),256).TryReadAsync(p,default)==null,"other peer isolation");
            Check(await new PoeticPageRetention(root,new string('d',64),peer,256).TryReadAsync(p,default)==null,"other profile isolation");
            string cached=Directory.GetFiles(Path.Combine(root,profile,peer),"*.page").Single();
            File.SetLastWriteTimeUtc(cached,DateTime.UtcNow-TimeSpan.FromHours(25));
            Check(await new PoeticPageRetention(root,profile,peer,256).TryReadAsync(p,default)==null,"expired page not reused");
            await new PoeticPageRetention(root,profile,peer,256).StoreAsync(p,first,default);
            var bad=first.ToArray();bad[0]^=1;
            await File.WriteAllBytesAsync(cached,bad);
            Check(await new PoeticPageRetention(root,profile,peer,256).TryReadAsync(p,default)==null,"corrupt retained page rejected");
            var bounded=new PoeticPageRetention(root,profile,peer,32);
            await bounded.StoreAsync(p,first,default);
            Check(await bounded.TryReadAsync(p,default)==null,"retained byte bound");
            Console.WriteLine("Native page inventory, wire and authorized retention checks passed.");
        }finally{Directory.Delete(temp,true);}
    }
}
