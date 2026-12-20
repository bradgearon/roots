// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed record LiveRoomRegistration(string Title,string[] Members,bool Encounter=true);
internal sealed partial class DesktopMeshService
{
    sealed record LiveRoom(string Address,string Title,string[] Members);
    string LiveRoomRoot=>Path.Combine(_directory,"LiveRooms");
    string RoomPath(Guid id)=>Path.Combine(LiveRoomRoot,id.ToString("N"));

    internal object RegisterLiveRoom(LiveRoomRegistration input)
    {
        lock(_gate){
            string leader=input.Encounter?EncounterLeader??throw new InvalidOperationException("Encounter identity unavailable."):_identity.Pin;
            if(string.IsNullOrWhiteSpace(input.Title)||input.Title.Length>120||input.Members==null||
                input.Members.Length is <1 or >8||input.Members.Any(p=>!(input.Encounter?EncounterAllowed(p):PrivateAllowed(p))))
                throw new ArgumentException("Choose explicitly authorized bound room participants.");
            PoeticProvider.EnsurePrivate(LiveRoomRoot);
            if(Directory.EnumerateDirectories(LiveRoomRoot).Take(256).Count()>=256)
                throw new InvalidOperationException("Room registry full; archive closed rooms locally.");
            var id=Guid.NewGuid();string dir=RoomPath(id);
            PoeticProvider.EnsurePrivate(dir);
            Directory.CreateDirectory(Path.Combine(dir,"pending"));Directory.CreateDirectory(Path.Combine(dir,"claimed"));
            var room=new LiveRoom(new CognitiveLotusAddress(leader,id).ToString(),input.Title,input.Members.Distinct(StringComparer.Ordinal).ToArray());
            File.WriteAllText(Path.Combine(dir,"room.json"),JsonSerializer.Serialize(room,WireOptions));
            return new {room.Address,room.Title,Directory=dir};
        }
    }
    LiveRoom? ReadRoom(string dir)
    {
        string p=Path.Combine(dir,"room.json");
        if(!File.Exists(p)||new FileInfo(p).Length>8192)return null;
        return JsonSerializer.Deserialize<LiveRoom>(File.ReadAllText(p),WireOptions);
    }
    static (string Status,string Transcript) ReadRoomSnapshot(string dir)
    {
        string path=Path.Combine(dir,"snapshot");
        if(!File.Exists(path))return ("Waiting for MEOW","");
        using var stream=new FileStream(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
        if(stream.Length>66000)throw new IOException("Room snapshot extent.");
        using var reader=new StreamReader(stream,Encoding.UTF8);
        string state=reader.ReadLine()??"Unavailable";
        if(state!="Closed"&&DateTime.UtcNow-File.GetLastWriteTimeUtc(path)>TimeSpan.FromSeconds(10))state="Disconnected";
        if(state is not ("Ready" or "Generating" or "Closed" or "Disconnected"))state="Unavailable";
        return (state,reader.ReadToEnd());
    }
    object LiveRoomControl(string leader,string member,string op,JsonObject? data)
    {
        if(op=="lotus.cognitive.room.list.v1"){
            var items=new List<object>();
            if(Directory.Exists(LiveRoomRoot))
                foreach(string dir in Directory.EnumerateDirectories(LiveRoomRoot).Take(256)){
                    var r=ReadRoom(dir);
                    if(r==null||CognitiveLotusAddress.Parse(r.Address).Primary!=leader||!r.Members.Contains(member,StringComparer.Ordinal))continue;
                    items.Add(new {r.Address,r.Title,Status=ReadRoomSnapshot(dir).Status});
                }
            return new {primary=leader,items};
        }
        string address=data?["address"]?.GetValue<string>()??"";
        var key=CognitiveLotusAddress.Parse(address);
        if(key.Primary!=leader)throw new ArgumentException("Room identity mismatch.");
        string path=RoomPath(key.Id);
        var room=ReadRoom(path);
        if(room==null||room.Address!=address||!room.Members.Contains(member,StringComparer.Ordinal))
            throw new ArgumentException("Room unavailable.");
        var snapshot=ReadRoomSnapshot(path);
        if(op=="lotus.cognitive.room.open.v1")
            return new {room.Address,room.Title,Status=snapshot.Status,snapshot.Transcript};
        if(op!="lotus.cognitive.room.message.v1")throw new ArgumentException("Unknown room operation.");
        if(!Guid.TryParse(data?["requestId"]?.GetValue<string>(),out var id)||id==Guid.Empty)
            throw new ArgumentException("Room request identity.");
        string text=data?["text"]?.GetValue<string>()??"";
        if(string.IsNullOrWhiteSpace(text)||text.Contains('\0')||Encoding.UTF8.GetByteCount(text)>8192)
            throw new ArgumentException("Room input extent.");
        string body="Participant "+member[..12]+": "+text;
        string pending=Path.Combine(path,"pending"),claimed=Path.Combine(path,"claimed");
        string suffix="-"+id.ToString("N")+".msg";
        var all=Directory.EnumerateFiles(pending,"*.msg").Concat(Directory.EnumerateFiles(claimed,"*.msg")).ToArray();
        foreach(var file in all.Where(f=>f.EndsWith(suffix,StringComparison.Ordinal))){
            string existing;
            try{existing=File.ReadAllText(file);}catch(FileNotFoundException){existing=File.ReadAllText(Path.Combine(claimed,Path.GetFileName(file)));}
            if(existing!=body)throw new ArgumentException("Room request conflict.");
            return new {address,requestId=id,status="Received"};
        }
        if(snapshot.Status is not ("Ready" or "Generating")||all.Length>=1024||
            Directory.EnumerateFiles(pending,"*.msg").Take(8).Count()>=8)
            throw new InvalidOperationException("Room offline or input queue full.");
        // Timestamp-order mailbox, serialized by the existing Mesh gate.
        string name=DateTime.UtcNow.Ticks.ToString("D19")+suffix;
        string temp=Path.Combine(pending,name+".tmp");
        File.WriteAllText(temp,body,new UTF8Encoding(false));
        File.Move(temp,Path.Combine(pending,name));
        return new {address,requestId=id,status="Received"};
    }
}
