// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    // Reuse the existing authenticated need/deliver graph operation.
    // No telephone notes, contact identities, transcripts or audio leave
    // the local device. The local owner explicitly approves topic + peers.
    internal Task<TelephoneEvidence[]> TelephoneKnowledgeAsync(TelephoneKnowledgeRequest request,CancellationToken ct)=>
        ScopedKnowledgeAsync(request.Topic,request.Peers,ct);

    // Shared by owner-authorized telephone and development knowledge needs.
    // Keep the existing evidence wire shape for compatibility.
    internal async Task<TelephoneEvidence[]> ScopedKnowledgeAsync(string topic,string[] peers,CancellationToken ct)
    {
        if(topic==null||!MeshGraphItem.ValidTopic(topic)||peers==null||
            peers.Length>3||peers.Any(p=>!MeshGraphItem.IsHash(p))||
            peers.Distinct(StringComparer.Ordinal).Count()!=peers.Length)
            throw new ArgumentException("Invalid scoped knowledge need.");
        foreach(string peer in peers)if(!PrivateAllowed(peer))throw new ArgumentException("Axon not bound or enabled.");
        var result=TelephoneLocalEvidence(_tree,topic).ToList();
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct,_lifetime.Token);
        deadline.CancelAfter(TimeSpan.FromSeconds(12));
        var sessions=new Dictionary<string,Session>(StringComparer.Ordinal);
        try
        {
            foreach(string pin in peers)
            {
                if(!PrivateAllowed(pin))throw new IOException("Axon withdrawn.");
                string id=Guid.NewGuid().ToString("D");
                var message=Message("need");message["request_id"]=id;message["topic"]=topic;
                message["language"]="en";message["limit"]=3;
                var (header,_)=await ExchangeAsync(pin,sessions,message,deadline.Token);
                if(!PrivateAllowed(pin)||S(header,"op")!="deliver"||S(header,"request_id")!=id||
                    header["items"] is not JsonArray items||items.Count>3)
                    throw new InvalidDataException("Knowledge delivery mismatch.");
                foreach(var row in items)
                {
                    using var doc=JsonDocument.Parse(row!.ToJsonString(WireOptions));
                    var item=MeshGraphItem.Parse(doc.RootElement);
                    if(item.Kind=="fragment"&&item.Matches(topic)&&!item.Source.StartsWith("record.experience",StringComparison.Ordinal))
                        result.Add(new(pin,item.Id,item.Digest,MeshGraphItem.Safe(item.Text,500)));
                }
            }
            return result.DistinctBy(x=>x.Id).Take(12).ToArray();
        }
        finally{foreach(var session in sessions.Values)session.Dispose();}
    }
    internal static TelephoneEvidence[] TelephoneLocalEvidence(DesktopTreeService tree,string topic)
    {
        if(!MeshGraphItem.ValidTopic(topic))throw new ArgumentException("Invalid knowledge topic.");
        return tree.Catalog().Values.Where(i=>i.Kind=="fragment"&&i.Matches(topic)&&
            !i.Source.StartsWith("record.experience",StringComparison.Ordinal))
            .OrderBy(i=>i.RetrievalRank).ThenBy(i=>i.Id,StringComparer.Ordinal).Take(3)
            .Select(i=>new TelephoneEvidence("local",i.Id,i.Digest,MeshGraphItem.Safe(i.Text,500))).ToArray();
    }
}
