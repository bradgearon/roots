// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;

namespace Wds.Roots.Api.Lotus;

// Stable identity, not a network locator or bearer credential.
public sealed record CognitiveLotusAddress(string Primary,Guid Id)
{
    public override string ToString()=>$"root://id/{Primary}/lotus/{Id:N}";
    public static CognitiveLotusAddress Parse(string value)
    {
        const string prefix="root://id/";
        if(value==null||!value.StartsWith(prefix,StringComparison.Ordinal))throw new ArgumentException("Invalid Lotus address.");
        var parts=value[prefix.Length..].Split('/');
        if(parts.Length!=3||!PoeticCache.IsDigest(parts[0])||parts[0]==PoeticCache.EmptyDigest||
            parts[1]!="lotus"||!Guid.TryParseExact(parts[2],"N",out var id)||id==Guid.Empty)
            throw new ArgumentException("Invalid Lotus address.");
        var address=new CognitiveLotusAddress(parts[0],id);
        if(address.ToString()!=value)throw new ArgumentException("Use the canonical Lotus address.");
        return address;
    }
}

public static class CognitiveModels
{
    public const string Gemma="six-stars-gemma",Native="native-kv";
    public static bool Known(string? id)=>id is null or Gemma or Native;
    public static bool ValidKnowledgeTopic(string? topic)=>topic==null||
        (topic.Length is >0 and <=80&&topic!="*"&&!topic.Any(c=>char.IsControl(c)||c is '<' or '>' or '|'));
    public static void Validate(CognitiveCreate request)
    {
        if(!Known(request.ModelId)||!ValidKnowledgeTopic(request.KnowledgeTopic)||
            request.ModelId==Gemma&&request.Worker!=null||
            request.KnowledgeTopic!=null&&request.ModelId!=Gemma)
            throw new ArgumentException("Invalid Lotus intelligence or knowledge scope.");
    }
}
public sealed record CognitiveModelChoice(string Id,string Label,bool Configured,string? ExecutionBlock=null)
{
    public override string ToString()=>Label+(Configured?"":" · not configured");
}
public sealed record CognitiveCreate(Guid Id,string Title,string Objective,string? Worker=null,string[]? Participants=null,
    string? ModelId=null,string? KnowledgeTopic=null);
public sealed record CognitiveCreateOn(string Leader,CognitiveCreate Request);
public sealed record CognitiveCatalogOn(string Leader,int After=0);
public sealed record CognitiveJoin(string Address,Guid RequestId,string[] Nodes);
public sealed record CognitiveJoinDecision(string Address,Guid RequestId,bool Approve);
public sealed record CognitiveJoinRecord(Guid RequestId,string Actor,string[] Nodes,string Status,DateTimeOffset At);
public sealed record CognitiveJoinReceipt(string Address,Guid RequestId,string Status);
public sealed record CognitiveOpen(string Address,int After=0);
public sealed record CognitiveInstruction(string Address,Guid RequestId,string Text);
public sealed record CognitiveArm(string? Owner);
public sealed record CognitiveLotusInfo(string Address,string Title,string Objective,string Primary,string? Worker,DateTimeOffset Created,string? Creator=null,string[]? Participants=null,string? ModelId=null,string? KnowledgeTopic=null)
{
    public string Owner=>Creator??Primary;
    public string[] Members=>new[]{Primary,Owner,Worker}.OfType<string>()
        .Concat(Participants??[]).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
    public bool Contains(string actor)=>Members.Contains(actor,StringComparer.Ordinal);
    public bool CanManage(string actor)=>actor==Primary||actor==Owner;
}
public sealed record CognitiveCatalog(int After=0);
public sealed record CognitiveListEntry(string Address,string Title,string Status,int Pending);
public sealed record CognitiveCatalogPage(string Primary,bool CanCreate,bool Configured,bool Ready,string? Model,
    CognitivePeer[] Workers,CognitiveListEntry[] Items,int? Next,string? ExecutionBlock=null,CognitiveModelChoice[]? Models=null);
public sealed record CognitiveEvent(int Sequence,Guid RequestId,string Kind,string Actor,string Text,DateTimeOffset At,
    PoeticMetrics? Metrics=null,PoeticTransfer? Transfer=null,PoeticPageStats? PageStats=null);
public sealed record CognitiveSummary(CognitiveLotusInfo Info,int EventCount,int Pending,string Status,string? ExecutionBlock=null);
public sealed record CognitiveView(CognitiveSummary Summary,CognitiveEvent[] Events,CognitiveJoinRecord[]? JoinRequests=null);
public sealed record CognitivePeer(string Pin,string Host,bool CanWork=true)
{
    public override string ToString()=>Host+" · "+Pin[..Math.Min(12,Pin.Length)];
}
public sealed record CognitiveStatus(string LocalPin,bool Ready,bool Busy,string? Model,string? Profile,
    CognitivePeer[] Peers,string? ArmedOwner,DateTimeOffset ArmUntil,bool AstroSharing,string? EncounterPin=null,int EncounterPort=0,CognitiveModelChoice[]? Models=null);
public sealed record CognitiveTurn(CognitiveLotusInfo Info,CognitiveEvent Instruction,CognitiveEvent[] History);

// Primary-owned, private, write-before-ack journal. The journal is the
// instruction ordering authority; native state is an execution optimization.
public sealed class CognitiveLotusStore
{
    const int MaxLotuses=256,MaxInstructions=256,MaxPending=8,MaxParticipants=8,MaxJoinRequests=64;
    readonly string directory,primary;
    readonly string? encounterPrimary;
    readonly object gate=new();
    readonly Dictionary<Guid,Document> documents=new();
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    sealed record Document(CognitiveLotusInfo Info,CognitiveEvent[] Events,CognitiveJoinRecord[]? Joins=null);
    public CognitiveLotusStore(string directory,string primary,string? encounterPrimary=null)
    {
        if(!PoeticCache.IsDigest(primary)||primary==PoeticCache.EmptyDigest)throw new ArgumentException("Primary identity.");
        this.directory=directory;this.primary=primary;
        if(encounterPrimary!=null&&(!ValidPin(encounterPrimary)||encounterPrimary==primary))throw new ArgumentException("Encounter primary identity.");
        this.encounterPrimary=encounterPrimary;
        PoeticProvider.EnsurePrivate(directory);
        foreach(var path in Directory.EnumerateFiles(directory,"*.json"))
        {
            if(!Guid.TryParseExact(Path.GetFileNameWithoutExtension(path),"N",out var id))continue;
            if(documents.Count>=MaxLotuses||new FileInfo(path).Length>32L*1024*1024)
                throw new InvalidDataException("Lotus journal bounds.");
            var doc=JsonSerializer.Deserialize<Document>(File.ReadAllText(path),Json)??throw new InvalidDataException("Lotus journal.");
            var address=CognitiveLotusAddress.Parse(doc.Info.Address);
            if(address.Id!=id||!IsLocal(address.Primary)||doc.Info.Primary!=address.Primary||!PoeticCache.IsDigest(doc.Info.Owner)||
                !CognitiveModels.Known(doc.Info.ModelId)||!CognitiveModels.ValidKnowledgeTopic(doc.Info.KnowledgeTopic)||
                doc.Info.ModelId==CognitiveModels.Gemma&&doc.Info.Worker!=null||doc.Info.KnowledgeTopic!=null&&doc.Info.ModelId!=CognitiveModels.Gemma||
                doc.Info.Participants is {Length:>MaxParticipants}||doc.Info.Members.Any(p=>!ValidPin(p))||
                doc.Joins is {Length:>MaxJoinRequests}||doc.Events.Where((e,i)=>e.Sequence!=i+1).Any())throw new InvalidDataException("Lotus journal identity/order.");
            // Never silently replay an uncertain execution after host restart.
            foreach(var pending in Pending(doc).Where(p=>doc.Events.Any(e=>e.RequestId==p.RequestId&&e.Kind=="Started")).ToArray())
                doc=With(doc,pending.RequestId,"Interrupted",doc.Info.Primary,"Host restarted; submit a new instruction to continue.");
            Save(id,doc);
        }
    }
    static bool Terminal(CognitiveEvent e)=>e.Kind is "Output" or "Failed" or "Interrupted";
    static IEnumerable<CognitiveEvent> Pending(Document d)
    {
        var done=d.Events.Where(Terminal).Select(e=>e.RequestId).ToHashSet();
        return d.Events.Where(e=>e.Kind=="Instruction"&&!done.Contains(e.RequestId));
    }
    static CognitiveSummary Summary(Document d)
    {
        var pending=Pending(d).ToArray();
        string status=pending.Length>0?(d.Events.Any(e=>e.RequestId==pending[0].RequestId&&e.Kind=="Started")?"Running":"Queued"):
            d.Events.LastOrDefault(Terminal)?.Kind switch{"Failed"=>"Failed","Interrupted"=>"Interrupted",_=>"Ready"};
        return new(d.Info,d.Events.Length,pending.Length,status);
    }
    static Document With(Document d,Guid request,string kind,string actor,string text,PoeticMetrics? metrics=null,PoeticTransfer? transfer=null,PoeticPageStats? pageStats=null)=>
        d with{Events=[..d.Events,new(d.Events.Length+1,request,kind,actor,text,DateTimeOffset.UtcNow,metrics,transfer,pageStats)]};
    void Save(Guid id,Document doc)
    {
        PoeticProvider.Atomic(Path.Combine(directory,id.ToString("N")+".json"),doc);
        documents[id]=doc;
    }
    static bool ValidPin(string? pin)=>PoeticCache.IsDigest(pin)&&pin!=PoeticCache.EmptyDigest;
    static string[] Nodes(IEnumerable<string>? nodes)
    {
        var result=(nodes??[]).Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal).ToArray();
        if(result.Length>MaxParticipants||result.Any(p=>!ValidPin(p)))throw new ArgumentException("Invalid Lotus participants.");
        return result;
    }
    bool IsLocal(string pin)=>pin==primary||pin==encounterPrimary;
    bool Manager(CognitiveLotusInfo info,string actor)=>actor==primary||info.CanManage(actor);
    Document Find(string address)
    {
        var key=CognitiveLotusAddress.Parse(address);
        if(!IsLocal(key.Primary)||!documents.TryGetValue(key.Id,out var doc)||doc.Info.Address!=address)throw new ArgumentException("Lotus unavailable.");
        return doc;
    }
    Document Get(string address,string actor)
    {
        var doc=Find(address);
        if(actor!=primary&&!doc.Info.Contains(actor))throw new ArgumentException("Lotus unavailable to this identity.");
        return doc;
    }
    static void Text(string text,int max)
    {
        if(string.IsNullOrWhiteSpace(text)||text.Length>max||text.Contains('\0'))throw new ArgumentException("Invalid Lotus text.");
    }
    public CognitiveSummary Create(CognitiveCreate request,string? creator=null,string? addressPrimary=null)
    {
        creator??=primary;
        addressPrimary??=primary;
        if(!IsLocal(addressPrimary))throw new ArgumentException("Unknown local Lotus leader identity.");
        if(!PoeticCache.IsDigest(creator)||creator==PoeticCache.EmptyDigest)
            throw new ArgumentException("Invalid creator identity.");
        Text(request.Title,160);Text(request.Objective,6000);CognitiveModels.Validate(request);
        if(request.Id==Guid.Empty||request.Worker!=null&&(!PoeticCache.IsDigest(request.Worker)||
            IsLocal(request.Worker)||request.Worker==creator||request.Worker==PoeticCache.EmptyDigest))throw new ArgumentException("Invalid Lotus identity or worker.");
        var participants=Nodes(request.Participants).Where(p=>!IsLocal(p)&&p!=creator&&p!=request.Worker).ToArray();
        lock(gate)
        {
            if(documents.TryGetValue(request.Id,out var old))
            {
                if(old.Info.Primary!=addressPrimary||old.Info.Owner!=creator||old.Info.Title!=request.Title||old.Info.Objective!=request.Objective||old.Info.Worker!=request.Worker||old.Info.ModelId!=request.ModelId||old.Info.KnowledgeTopic!=request.KnowledgeTopic||!(old.Info.Participants??[]).SequenceEqual(participants))
                    throw new ArgumentException("Lotus creation ID already used.");
                return Summary(old);
            }
            if(documents.Count>=MaxLotuses||creator!=primary&&documents.Values.Count(d=>d.Info.Owner==creator)>=32)
                throw new InvalidOperationException("Lotus journal capacity.");
            var info=new CognitiveLotusInfo(new CognitiveLotusAddress(addressPrimary,request.Id).ToString(),request.Title,request.Objective,
                addressPrimary,request.Worker,DateTimeOffset.UtcNow,creator,participants,request.ModelId,request.KnowledgeTopic);
            var doc=With(new(info,[]),request.Id,"Instruction",creator,"Begin working on the objective.");
            Save(request.Id,doc);return Summary(doc);
        }
    }
    public CognitiveSummary[] List(){lock(gate)return documents.Values.OrderByDescending(d=>d.Info.Created).Select(Summary).ToArray();}
    public (CognitiveListEntry[] Items,int? Next) Catalog(string actor,int after,Func<CognitiveSummary,CognitiveSummary>? describe=null,string? addressPrimary=null)
    {
        if(after<0||after>MaxLotuses)throw new ArgumentException("Invalid Lotus catalog cursor.");
        lock(gate)
        {
            var items=documents.Values.Where(d=>(actor==primary||d.Info.Contains(actor))&&(addressPrimary==null||d.Info.Primary==addressPrimary))
                .OrderByDescending(d=>d.Info.Created).ThenBy(d=>d.Info.Address,StringComparer.Ordinal)
                .Select(d=>{var s=Summary(d);s=describe?.Invoke(s)??s;return new CognitiveListEntry(d.Info.Address,d.Info.Title,s.Status,s.Pending);}).ToArray();
            int next=Math.Min(items.Length,after+24);
            return (items.Skip(after).Take(24).ToArray(),next<items.Length?next:null);
        }
    }
    public CognitiveView Open(CognitiveOpen request,string actor)
    {
        lock(gate)
        {
            var doc=Get(request.Address,actor);
            if(request.After<0||request.After>doc.Events.Length)throw new ArgumentException("Invalid event cursor.");
            // Stay inside the existing authenticated Mesh JSON frame bound.
            return new(Summary(doc),doc.Events.Skip(request.After).Take(2).ToArray(),
                Manager(doc.Info,actor)?(doc.Joins??[]).Where(j=>j.Status=="Pending").ToArray():null);
        }
    }
    // A public address names a private journal. A bound requester can ask to
    // join, but sees neither objective nor history until a manager approves.
    public CognitiveJoinReceipt Join(CognitiveJoin request,string actor)
    {
        if(!ValidPin(actor)||request.RequestId==Guid.Empty)throw new ArgumentException("Invalid join request.");
        var selected=Nodes(request.Nodes).Where(p=>p!=actor).ToArray();
        lock(gate)
        {
            var doc=Find(request.Address);
            if(actor==primary)actor=doc.Info.Primary;
            selected=selected.Where(p=>p!=actor&&!IsLocal(p)).ToArray();
            var joins=doc.Joins??[];
            var existing=joins.FirstOrDefault(j=>j.RequestId==request.RequestId);
            if(existing!=null){
                if(existing.Actor!=actor||!existing.Nodes.SequenceEqual(selected))throw new ArgumentException("Join ID already used.");
                return new(request.Address,request.RequestId,existing.Status);
            }
            if(doc.Info.Contains(actor)&&selected.All(doc.Info.Contains))return new(request.Address,request.RequestId,"Approved");
            // Retries with a new request ID don't create repeated pending invitations.
            var pending=joins.FirstOrDefault(j=>j.Status=="Pending"&&j.Actor==actor);
            if(pending!=null){
                if(!pending.Nodes.SequenceEqual(selected))throw new ArgumentException("Resolve the existing pending join before changing its participants.");
                return new(request.Address,pending.RequestId,"Pending");
            }
            if(joins.Length>=MaxJoinRequests||joins.Count(j=>j.Status=="Pending")>=8)throw new InvalidOperationException("Lotus join capacity.");
            var join=new CognitiveJoinRecord(request.RequestId,actor,selected,"Pending",DateTimeOffset.UtcNow);
            Save(CognitiveLotusAddress.Parse(request.Address).Id,doc with{Joins=[..joins,join]});
            return new(request.Address,join.RequestId,join.Status);
        }
    }
    public CognitiveJoinReceipt Decide(CognitiveJoinDecision request,string actor,Func<string,bool> bound)
    {
        lock(gate)
        {
            var doc=Get(request.Address,actor);
            if(!Manager(doc.Info,actor))throw new ArgumentException("Only the Lotus leader or creator can manage membership.");
            if(actor==primary)actor=doc.Info.Primary;
            var joins=doc.Joins??[];
            var join=joins.SingleOrDefault(j=>j.RequestId==request.RequestId)??throw new ArgumentException("Unknown join request.");
            if(join.Status!="Pending")return new(request.Address,join.RequestId,join.Status);
            if(request.Approve){
                var added=join.Nodes.Append(join.Actor).Where(p=>!doc.Info.Contains(p)).ToArray();
                if(added.Any(p=>!bound(p)))throw new ArgumentException("All new members must be bound private Axons on the leader.");
                var participants=Nodes((doc.Info.Participants??[]).Concat(added));
                doc=doc with{Info=doc.Info with{Participants=participants}};
                doc=With(doc,join.RequestId,"Membership",actor,"Approved Lotus participants: "+string.Join(", ",added));
            }
            string status=request.Approve?"Approved":"Declined";
            Save(CognitiveLotusAddress.Parse(request.Address).Id,doc with{Joins=joins.Select(j=>j.RequestId==join.RequestId?j with{Status=status}:j).ToArray()});
            return new(request.Address,join.RequestId,status);
        }
    }
    public CognitiveEvent Instruct(CognitiveInstruction request,string actor)
    {
        Text(request.Text,6000);if(request.RequestId==Guid.Empty)throw new ArgumentException("Instruction ID required.");
        lock(gate)
        {
            var doc=Get(request.Address,actor);
            if(actor==primary)actor=doc.Info.Primary;
            var old=doc.Events.FirstOrDefault(e=>e.RequestId==request.RequestId&&e.Kind=="Instruction");
            if(old!=null)
            {
                if(old.Actor!=actor||old.Text!=request.Text)throw new ArgumentException("Instruction ID already used.");
                return old;
            }
            if(Pending(doc).Count()>=MaxPending||doc.Events.Count(e=>e.Kind=="Instruction")>=MaxInstructions)
                throw new InvalidOperationException("Lotus instruction capacity.");
            doc=With(doc,request.RequestId,"Instruction",actor,request.Text);
            Save(CognitiveLotusAddress.Parse(request.Address).Id,doc);return doc.Events[^1];
        }
    }
    public CognitiveTurn? StartNext(Func<CognitiveLotusInfo,bool>? eligible=null)
    {
        lock(gate)
        {
            var next=documents.Values.Where(d=>eligible==null||eligible(d.Info)).Select(d=>(Doc:d,Instruction:Pending(d).FirstOrDefault()))
                .Where(x=>x.Instruction!=null).OrderBy(x=>x.Instruction!.At).FirstOrDefault();
            if(next.Doc==null||next.Instruction==null)return null;
            var doc=next.Doc;var instruction=next.Instruction;
            if(doc.Events.Any(e=>e.RequestId==instruction.RequestId&&e.Kind=="Started"))
                throw new InvalidOperationException("Concurrent Lotus execution.");
            var priorIds=doc.Events.Where(e=>e.Kind=="Instruction"&&e.Sequence<instruction.Sequence).Select(e=>e.RequestId).ToHashSet();
            var history=doc.Events.Where(e=>priorIds.Contains(e.RequestId)&&(e.Kind is "Instruction" or "Output")).ToArray();
            Save(CognitiveLotusAddress.Parse(doc.Info.Address).Id,With(doc,instruction.RequestId,"Started",doc.Info.Primary,"Primary accepted execution."));
            return new(doc.Info,instruction,history);
        }
    }
    public void Record(CognitiveTurn turn,string kind,string actor,string text,PoeticMetrics? metrics=null,PoeticTransfer? transfer=null,PoeticPageStats? pageStats=null)
    {
        if(kind is not ("Stage" or "Output" or "Failed" or "Interrupted")||text==null||text.Length>12000)
            throw new ArgumentException("Invalid execution event.");
        lock(gate)
        {
            var doc=Get(turn.Info.Address,primary);var id=turn.Instruction.RequestId;
            if(doc.Events.Any(e=>e.RequestId==id&&Terminal(e))&&kind is "Failed" or "Interrupted")return; // Accepted output is final.
            if(!doc.Events.Any(e=>e.RequestId==id&&e.Kind=="Started")||doc.Events.Any(e=>e.RequestId==id&&Terminal(e)))
                throw new InvalidOperationException("Stale Lotus execution.");
            if(actor!=primary&&actor!=doc.Info.Worker)throw new ArgumentException("Unknown worker.");
            if(actor==primary)actor=doc.Info.Primary;
            Save(CognitiveLotusAddress.Parse(doc.Info.Address).Id,With(doc,id,kind,actor,text,metrics,transfer,pageStats));
        }
    }
}
