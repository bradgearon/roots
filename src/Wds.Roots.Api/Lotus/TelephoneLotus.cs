// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Telephone is an enduring purpose, not an RFCOMM session. Never rotate its
// actor or implicitly repeat an external call after a process restart.
public enum TelephoneStage { Draft, AwaitingCall, Listening, Thinking, Speaking, Completed, Blocked, Interrupted, Canceled }
public sealed record TelephoneEvidence(string Peer,string Id,string Digest,string Text);
public sealed record TelephoneNeed(string Id,string Topic,string Status,TelephoneEvidence[] Evidence);
public sealed record TelephoneLotus(string Id,string Who,string Notes,string Actor,TelephoneStage Stage,
    string Attempt,long Revision,DateTimeOffset Updated,string Summary,string Reason,int Turns,
    TelephoneNeed[] Needs)
{
    public const string FixedActor="astral-stream";
    public bool Active=>Stage is TelephoneStage.AwaitingCall or TelephoneStage.Listening or TelephoneStage.Thinking or TelephoneStage.Speaking;
}
public sealed record TelephoneKnowledgeRequest(string Topic,string[] Peers);

public sealed class TelephoneLotusStore
{
    public static string DefaultDirectory=>Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Roots","Lotuses","Telephone");
    readonly string root;
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web){WriteIndented=true};
    public TelephoneLotusStore(string? directory=null)
    {
        root=directory??DefaultDirectory;Directory.CreateDirectory(root);
        if(!OperatingSystem.IsWindows())File.SetUnixFileMode(root,UnixFileMode.UserRead|UnixFileMode.UserWrite|UnixFileMode.UserExecute);
    }
    static string Id(string id)=>Guid.TryParseExact(id,"N",out var value)&&value.ToString("N")==id?id:throw new ArgumentException("Invalid Lotus ID.");
    string PathFor(string id)=>Path.Combine(root,Id(id)+".json");
    static string Field(string? s,int max,bool required=true)
    {
        s=s?.Trim()??"";
        if((required&&s.Length==0)||s.Length>max||s.Contains('\0'))throw new ArgumentException("Invalid Lotus field.");
        return s;
    }
    // Separate lock file protects read/modify/replace across the desktop UI,
    // elevated speech worker and local host. No lock is held during inference.
    FileStream Lock(string id)
    {
        var end=Environment.TickCount64+2000;
        while(true)
        {
            try{return new FileStream(PathFor(id)+".lock",FileMode.OpenOrCreate,FileAccess.ReadWrite,FileShare.None);}
            catch(IOException) when(Environment.TickCount64<end){Thread.Sleep(20);}
        }
    }
    TelephoneLotus ReadUnlocked(string id)
    {
        var item=JsonSerializer.Deserialize<TelephoneLotus>(File.ReadAllText(PathFor(id)),Json)
            ??throw new InvalidDataException("Invalid Telephone Lotus.");
        if(item.Id!=id||item.Actor!=TelephoneLotus.FixedActor||item.Revision<1)throw new InvalidDataException("Invalid Lotus identity.");
        return item;
    }
    void Save(TelephoneLotus item)
    {
        string path=PathFor(item.Id),temp=path+"."+Guid.NewGuid().ToString("N")+".tmp";
        try
        {
            using(var stream=new FileStream(temp,FileMode.CreateNew,FileAccess.Write,FileShare.None))
            {JsonSerializer.Serialize(stream,item,Json);stream.Flush(true);}
            if(!OperatingSystem.IsWindows())File.SetUnixFileMode(temp,UnixFileMode.UserRead|UnixFileMode.UserWrite);
            File.Move(temp,path,true);
        }
        finally{if(File.Exists(temp))File.Delete(temp);}
    }
    public TelephoneLotus Create(string who,string notes)
    {
        var item=new TelephoneLotus(Guid.NewGuid().ToString("N"),Field(who,160),Field(notes,6000),
            TelephoneLotus.FixedActor,TelephoneStage.Draft,"",1,DateTimeOffset.UtcNow,"","",0,[]);
        using var gate=Lock(item.Id);Save(item);return item;
    }
    public TelephoneLotus Read(string id){using var gate=Lock(id);return ReadUnlocked(id);}
    public TelephoneLotus[] List()=>Directory.EnumerateFiles(root,"*.json")
        .Select(p=>Path.GetFileNameWithoutExtension(p)).Where(p=>Guid.TryParseExact(p,"N",out _))
        .Select(Read).OrderByDescending(x=>x.Updated).ToArray();
    TelephoneLotus Change(string id,Func<TelephoneLotus,TelephoneLotus> change)
    {
        using var gate=Lock(id);var old=ReadUnlocked(id);var next=change(old);
        if(next.Id!=old.Id||next.Actor!=old.Actor||next.Who!=old.Who||next.Notes!=old.Notes)
            throw new InvalidOperationException("Immutable Lotus purpose.");
        next=next with {Revision=checked(old.Revision+1),Updated=DateTimeOffset.UtcNow};
        Save(next);return next;
    }
    public TelephoneLotus Start(string id)=>Change(id,x=>
    {
        if(x.Active||x.Stage is TelephoneStage.Completed or TelephoneStage.Canceled)
            throw new InvalidOperationException("This Lotus cannot start another attempt.");
        return x with {Attempt=Guid.NewGuid().ToString("N"),Stage=TelephoneStage.AwaitingCall,
            Reason="Manually dial the intended participant on the paired phone.",Turns=0};
    });
    public TelephoneLotus Stop(string id)=>Change(id,x=>x.Active?
        x with {Stage=TelephoneStage.Interrupted,Attempt="",Reason="Stopped by owner; no automatic redial."}:
        throw new InvalidOperationException("No active attempt."));
    public TelephoneLotus Cancel(string id)=>Change(id,x=>x.Stage==TelephoneStage.Completed?
        throw new InvalidOperationException("Completed Lotus."):
        x with {Stage=TelephoneStage.Canceled,Attempt="",Reason="Canceled by owner."});
    public TelephoneLotus Check(string id,string attempt)
    {
        var x=Read(id);
        if(!x.Active||x.Attempt!=attempt)throw new OperationCanceledException("Lotus attempt withdrawn.");
        return x;
    }
    public TelephoneLotus Checkpoint(string id,string attempt,TelephoneStage stage,string? summary=null,string? reason=null,bool turn=false)
        =>Change(id,x=>
    {
        if(!x.Active||x.Attempt!=attempt)throw new OperationCanceledException("Lotus attempt withdrawn.");
        if(stage is TelephoneStage.Draft or TelephoneStage.AwaitingCall or TelephoneStage.Canceled)
            throw new ArgumentException("Invalid worker state.");
        return x with {Stage=stage,Summary=summary==null?x.Summary:Field(summary,3000,false),
            Reason=reason==null?x.Reason:Field(reason,1000,false),Turns=checked(x.Turns+(turn?1:0))};
    });
    public TelephoneLotus AddNeed(string id,string attempt,string topic)
        =>Change(id,x=>
    {
        if(!x.Active||x.Attempt!=attempt)throw new OperationCanceledException();
        topic=Field(topic,80);
        if(topic=="*"||topic.Any(c=>char.IsControl(c)||c is '<' or '>' or '|'))throw new ArgumentException("Invalid knowledge topic.");
        if(x.Needs.Any(n=>n.Topic.Equals(topic,StringComparison.OrdinalIgnoreCase)))return x;
        if(x.Needs.Length>=16)throw new InvalidOperationException("Telephone knowledge budget exhausted.");
        return x with {Needs=[..x.Needs,new TelephoneNeed(Guid.NewGuid().ToString("N"),topic,"Pending",[])]};
    });
    // A mesh lookup may finish after the call ends; retain evidence only
    // on this same request, never silently restart a call.
    public TelephoneLotus ResolveNeed(string id,string needId,TelephoneEvidence[] evidence,string status)
        =>Change(id,x=>
    {
        if(status is not ("Delivered" or "Unavailable")||evidence.Length>12||
            !x.Needs.Any(n=>n.Id==needId))throw new ArgumentException("Invalid need delivery.");
        return x with {Needs=x.Needs.Select(n=>n.Id==needId?n with {Status=n.Evidence.Length>0||evidence.Length>0?"Delivered":status,Evidence=n.Evidence.Concat(evidence).DistinctBy(e=>(e.Peer,e.Id,e.Digest)).Take(12).ToArray()}:n).ToArray()};
    });
}
