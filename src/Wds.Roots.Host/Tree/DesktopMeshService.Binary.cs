// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    // Preserve the existing big-endian length framing on the authenticated
    // TLS stream. The inner Roots binary envelope has explicit little endian.
    // An opt-in marker in the old control reply precedes the bytes; there is
    // no second request, new port or new secure transport.
    static async Task WriteBinaryAsync(Stream stream,ReadOnlyMemory<byte> payload,CancellationToken ct)
    {
        if(payload.Length<RootsBinaryFrame.HeaderSize||payload.Length>FrameLimit)
            throw new InvalidDataException("Invalid binary frame length.");
        byte[] header=new byte[4];
        BinaryPrimitives.WriteInt32BigEndian(header,payload.Length);
        await stream.WriteAsync(header,ct);
        await stream.WriteAsync(payload,ct);
        await stream.FlushAsync(ct);
    }
    static async Task<byte[]> ReadBinaryAsync(Stream stream,int max,CancellationToken ct)
    {
        byte[] header=new byte[4];await stream.ReadExactlyAsync(header,ct);
        int size=BinaryPrimitives.ReadInt32BigEndian(header);
        if(size<RootsBinaryFrame.HeaderSize||size>Math.Min(max,FrameLimit))throw new InvalidDataException("Invalid binary frame length.");
        byte[] bytes=new byte[size];await stream.ReadExactlyAsync(bytes,ct);return bytes;
    }
    JsonObject RespondBinaryInventory(JsonObject request,out byte[]? binary)
    {
        binary=null;
        if(N(request,"version")!=1||!B(request,"graph"))return Error("unsupported_operation");
        string after=S(request,"after");
        if(after!=""&&!MeshGraphItem.IsHash(after))return Error("invalid_request");
        var catalog=_tree.Catalog();
        var selected=catalog.Values.Where(i=>string.CompareOrdinal(i.Id,after)>0)
            .Take(PageSize+1).ToArray();
        var rows=selected.Take(PageSize).Select(i=>new InventoryEntry(i.Id,i.Language,i.Topic,
            Math.Clamp(_demand.GetValueOrDefault(i.Id),0,1000))).ToArray();
        binary=KnowledgeInventory.Encode(rows,catalog.Count,selected.Length>PageSize);
        var response=Message("inventory");
        response["graph"]=true;response["binary_inventory_v1"]=true;
        return response;
    }
    static async Task<KnowledgeInventory?> ReadInventoryPayloadAsync(Session session,JsonObject request,JsonObject response,CancellationToken ct)
    {
        if(!B(response,"binary_inventory_v1"))return null;
        if(S(request,"op")!="inventory"||!B(request,"binary_inventory_v1")||S(response,"op")!="inventory"||
            !B(response,"graph")||response.ContainsKey("items"))
            throw new InvalidDataException("Unexpected binary inventory.");
        var bytes=await ReadBinaryAsync(session.Tls,KnowledgeInventory.MaxSize,ct);
        // Consume and validate the complete negotiated frame before the session
        // is reused; malformed data is not interpreted as legacy JSON.
        return KnowledgeInventory.Open(bytes);
    }
}
