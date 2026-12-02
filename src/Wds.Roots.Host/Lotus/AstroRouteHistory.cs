// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Host;

// A local Astroengram: exact peer/profile key, independently observed
// end-to-end result time and reliability, separately labeled signed offers.
// No input, output, request IDs, private routes or transferable credits.
internal sealed record AstroRouteStats(string Peer,string Profile,long Accepted,long Failed,double ObservedMs,
    long ObservedAt,double Prefill,double Decode,long OfferAt);
internal sealed class AstroRouteHistory
{
    internal const ushort Type=0x0203;
    const int Row=120,Limit=128;
    readonly object gate=new();
    readonly string path;
    readonly Dictionary<(string Peer,string Profile),AstroRouteStats> rows=new();
    long revision,saved;
    internal AstroRouteHistory(string path)
    {
        this.path=path;
        try{
            if(!File.Exists(path))return;
            if(new FileInfo(path).Length>24+Limit*Row)throw new InvalidDataException("Route history size.");
            var frame=File.ReadAllBytes(path);
            var c=RootsBinaryFrame.Read(frame,Type).Core;
            if(c.Length<4)throw new InvalidDataException("Route history prefix.");
            int count=checked((int)BinaryPrimitives.ReadUInt32LittleEndian(c));
            if(count>Limit||c.Length!=4+count*Row)throw new InvalidDataException("Route history rows.");
            for(int i=0;i<count;i++){
                var r=c.Slice(4+i*Row,Row);
                var value=new AstroRouteStats(Convert.ToHexString(r[..32]).ToLowerInvariant(),Convert.ToHexString(r.Slice(32,32)).ToLowerInvariant(),
                    BinaryPrimitives.ReadInt64LittleEndian(r[64..]),BinaryPrimitives.ReadInt64LittleEndian(r[72..]),
                    BinaryPrimitives.ReadDoubleLittleEndian(r[80..]),BinaryPrimitives.ReadInt64LittleEndian(r[88..]),
                    BinaryPrimitives.ReadDoubleLittleEndian(r[96..]),BinaryPrimitives.ReadDoubleLittleEndian(r[104..]),
                    BinaryPrimitives.ReadInt64LittleEndian(r[112..]));
                if(!Valid(value)||!rows.TryAdd((value.Peer,value.Profile),value))throw new InvalidDataException("Route history record.");
            }
        }catch(Exception e) when(e is IOException or ArgumentException or UnauthorizedAccessException or OverflowException or InvalidDataException){
            rows.Clear();Console.Error.WriteLine("Astro route history unavailable: "+e.GetType().Name);
        }
    }
    static string Hex(ReadOnlySpan<byte> b)=>Convert.ToHexString(b).ToLowerInvariant();
    static bool Rate(double v)=>double.IsFinite(v)&&v is >=0 and <=1_000_000;
    static bool Valid(AstroRouteStats s)=>s.Accepted is >=0 and <=1_000_000_000&&s.Failed is >=0 and <=1_000_000_000&&
        double.IsFinite(s.ObservedMs)&&s.ObservedMs is >=0 and <=60_000&&s.ObservedAt>=0&&Rate(s.Prefill)&&Rate(s.Decode)&&s.OfferAt>=0;
    AstroRouteStats Current(string peer,string profile)
    {
        if(rows.TryGetValue((peer,profile),out var s))return s;
        if(rows.Count>=Limit){var oldest=rows.MinBy(x=>Math.Max(x.Value.ObservedAt,x.Value.OfferAt));rows.Remove(oldest.Key);}
        return new(peer,profile,0,0,0,0,0,0,0);
    }
    internal AstroRouteStats? Get(string peer,ReadOnlySpan<byte> profile)
    {lock(gate)return rows.GetValueOrDefault((peer,Hex(profile)));}
    internal AstroRouteStats[] Snapshot(){lock(gate)return rows.Values.ToArray();}
    internal void Offer(AstroComputeOffer offer)
    {
        string profile=Hex(offer.Profile.Span);
        lock(gate){
            var s=Current(offer.Owner,profile);
            if(offer.IssuedUnixMs<s.OfferAt)return;
            rows[(s.Peer,s.Profile)]=s with{Prefill=offer.PrefillTokensPerSecond,Decode=offer.DecodeTokensPerSecond,OfferAt=offer.IssuedUnixMs};
            revision++;
        }
    }
    internal void Result(string peer,ReadOnlySpan<byte> profile,bool accepted,double elapsed)
    {
        if(profile.Length!=32||!double.IsFinite(elapsed))return;
        string id=Hex(profile);long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        lock(gate){
            var s=Current(peer,id);
            long a=Math.Min(1_000_000_000,s.Accepted+(accepted?1:0)),f=Math.Min(1_000_000_000,s.Failed+(accepted?0:1));
            double ms=Math.Clamp(elapsed,0,60_000);
            rows[(peer,id)]=s with{Accepted=a,Failed=f,ObservedAt=now,
                ObservedMs=accepted?(s.Accepted==0?ms:.75*s.ObservedMs+.25*ms):s.ObservedMs};
            revision++;
        }
    }
    // Caller invokes from background/control path, never the live renderer.
    internal void Flush()
    {
        AstroRouteStats[] copy;long version;
        lock(gate){if(saved==revision)return;copy=rows.Values.OrderBy(x=>x.Peer,StringComparer.Ordinal).ThenBy(x=>x.Profile,StringComparer.Ordinal).ToArray();version=revision;}
        var frame=RootsBinaryFrame.Allocate(Type,4+copy.Length*Row);var c=frame.AsSpan(20);
        BinaryPrimitives.WriteUInt32LittleEndian(c,(uint)copy.Length);
        for(int i=0;i<copy.Length;i++){
            var s=copy[i];var r=c.Slice(4+i*Row,Row);Convert.FromHexString(s.Peer).CopyTo(r);Convert.FromHexString(s.Profile).CopyTo(r[32..]);
            BinaryPrimitives.WriteInt64LittleEndian(r[64..],s.Accepted);BinaryPrimitives.WriteInt64LittleEndian(r[72..],s.Failed);
            BinaryPrimitives.WriteDoubleLittleEndian(r[80..],s.ObservedMs);BinaryPrimitives.WriteInt64LittleEndian(r[88..],s.ObservedAt);
            BinaryPrimitives.WriteDoubleLittleEndian(r[96..],s.Prefill);BinaryPrimitives.WriteDoubleLittleEndian(r[104..],s.Decode);
            BinaryPrimitives.WriteInt64LittleEndian(r[112..],s.OfferAt);
        }
        string temp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try{
            using(var stream=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                stream.Write(frame);stream.Flush(true);
            }
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(temp,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            File.Move(temp,path,true);
            lock(gate)saved=version;
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException){Console.Error.WriteLine("Astro route history write unavailable.");}
        finally{try{File.Delete(temp);}catch(IOException){}catch(UnauthorizedAccessException){}}
    }
}
