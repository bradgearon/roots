using System.Buffers.Binary;
using System.Text;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Surface;
using Wds.Roots.Tree;

internal static class NativePipeChecks
{
    static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
    static byte[] Fixture(string name)=>Convert.FromHexString(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,"fixtures",name+".hex")).Trim());
    internal static byte[] Begin(uint pid,ulong created,ulong window)
    {
        var f=RootsBinaryFrame.Allocate(SurfaceNativePipe.SceneBegin,20);var b=f.AsSpan(20);
        BinaryPrimitives.WriteUInt32LittleEndian(b,pid);BinaryPrimitives.WriteUInt64LittleEndian(b[4..],created);
        BinaryPrimitives.WriteUInt64LittleEndian(b[12..],window);return f;
    }
    internal static byte[] Item(ulong id,int x,int y,string text)
    {
        byte[] value=Encoding.UTF8.GetBytes(text);var f=RootsBinaryFrame.Allocate(SurfaceNativePipe.SceneItem,36+value.Length);var b=f.AsSpan(20);
        BinaryPrimitives.WriteUInt64LittleEndian(b,id);BinaryPrimitives.WriteInt32LittleEndian(b[8..],x);BinaryPrimitives.WriteInt32LittleEndian(b[12..],y);
        BinaryPrimitives.WriteInt32LittleEndian(b[16..],120);BinaryPrimitives.WriteInt32LittleEndian(b[20..],26);
        BinaryPrimitives.WriteUInt16LittleEndian(b[24..],(ushort)value.Length);BinaryPrimitives.WriteUInt16LittleEndian(b[26..],320);
        BinaryPrimitives.WriteUInt32LittleEndian(b[28..],0xffeeeeee);BinaryPrimitives.WriteUInt32LittleEndian(b[32..],0xff222222);
        value.CopyTo(b[36..]);return f;
    }
    internal static List<(string Source,string Replacement)> Pairs(byte[] bytes)
    {
        int offset=0;var result=new List<(string,string)>();
        while(bytes.Length-offset>=20){
            int size=checked(20+(int)BinaryPrimitives.ReadUInt32LittleEndian(bytes.AsSpan(offset+12)));
            if(size>bytes.Length-offset)break;
            var frame=bytes.AsSpan(offset,size);
            if(SurfaceNativePipe.Type(frame)==SurfaceNativePipe.ContentBatch)result.AddRange(SurfaceNativePipe.ReadContentBatch(frame));
            offset+=size;
        }
        return result;
    }
    internal static async Task RunAsync()
    {
        var raw=Fixture("native-observation");
        var observation=SurfaceObservation.FromBinary(raw,new HashSet<string>());
        Check(observation.Kind=="ocr"&&observation.Text=="日本"&&observation.Bounds.SequenceEqual(new[]{-4,10,80,30}),"Production observation parser native fixture.");
        var item=SurfaceNativePipe.ReadSceneItem(Fixture("native-scene-item"),"en");
        Check(item.Element==42&&item.X==-4&&item.Font16==320&&item.Text=="hello","Native fixture exact scene fields.");
        var epoch=Guid.NewGuid();byte[] marker=SurfaceNativePipe.EncodeEpoch(epoch.ToString("N"));
        using(var stream=new MemoryStream(marker)){
            var read=await SurfaceNativePipe.ReadAsync(stream,default);
            Check(read!.SequenceEqual(marker)&&SurfaceNativePipe.ReadEpoch(read)==epoch.ToString("N"),"Exact binary boundary.");
            Check(await SurfaceNativePipe.ReadAsync(stream,default)==null,"Clean EOF.");
        }
        string path=Path.Combine(Path.GetTempPath(),"roots-native-pipe-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        var capture=new ExperienceCaptureControl(path);var state=capture.Read();Guid run=Guid.NewGuid(),device=Guid.NewGuid();
        string logPath=Path.Combine(path,"obs.rbin");
        try{
            using(var log=new ExperienceBinaryLog(logPath)){
                Check(capture.TryCommit(state.Epoch,()=>Check(log.Append(device,run,Guid.ParseExact(state.Epoch,"N"),1,raw),"Binary observation append")),"Current epoch.");
                capture.SetEnabled(false);
                Check(!capture.TryCommit(state.Epoch,()=>log.Append(device,run,Guid.Empty,2,raw))&&log.Count==1,"Pause fences binary retention.");
            }
            using(var f=new FileStream(logPath,FileMode.Append))f.Write(new byte[]{1,2,3});
            using(var recovered=new ExperienceBinaryLog(logPath)){
                Check(recovered.Count==1&&recovered.Get(run,1)!.NativeFrame.Span.SequenceEqual(raw),"Recover partial tail and indexed exact bytes.");
                Check(!recovered.Append(device,run,Guid.Empty,1,raw),"Duplicate sequence rejected.");
            }
            string lazyPath=Path.Combine(path,"default.rbin");
            using(var lazy=new LazyExperienceBinaryLog(lazyPath,true)){
                Check(!File.Exists(lazyPath),"Default retention creates no file before an authorized observation.");
                Check(!capture.TryCommit(state.Epoch,()=>lazy.Append(device,run,Guid.ParseExact(state.Epoch,"N"),2,raw))&&
                    !File.Exists(lazyPath),"Paused capture does not create a binary sidecar.");
                capture.SetEnabled(true);var resumed=capture.Read();
                Check(capture.TryCommit(resumed.Epoch,()=>Check(lazy.Append(device,run,Guid.ParseExact(resumed.Epoch,"N"),2,raw),"Default binary retention")),"Resumed capture admits binary bytes.");
            }
            string optOut=Path.Combine(path,"disabled.rbin");
            using(var disabled=new LazyExperienceBinaryLog(optOut,false))
                Check(!disabled.Append(device,run,Guid.Empty,3,raw)&&!File.Exists(optOut),"Explicit binary retention opt-out.");
            Console.WriteLine("Production native binary capture fixture, pause fence, recovery, defaults and exact-byte index checks passed.");
        }finally{Directory.Delete(path,true);}
    }
}
