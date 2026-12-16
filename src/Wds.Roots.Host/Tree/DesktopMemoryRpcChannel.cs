// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;

namespace Wds.Roots.Host;

/// <summary>
/// Memory RPC adapter for a dedicated, already negotiated private REP/2
/// Axon session. No listener or public operation is registered here.
/// The dispatcher must grant/validate leases for channel.PeerId and keep
/// the native fabric alive. Do not use this on a shared multiplexed stream.
/// </summary>
internal static class DesktopMemoryRpcChannel
{
    internal const int RequestSize=32, ResponseSize=16, MaxChunk=1024*1024;
    static bool Header(ReadOnlySpan<byte> p)=>p.Length>=8&&p[0]==(byte)'R'&&p[1]==(byte)'M'&&p[2]==1&&
        p[4]==0&&p[5]==0&&p[6]==0&&p[7]==0;
    static ulong Value(ReadOnlySpan<byte> p,int offset)=>BinaryPrimitives.ReadUInt64LittleEndian(p[offset..]);
    internal static void ValidateRequest(ReadOnlySpan<byte> p)
    {
        if(p.Length!=RequestSize||!Header(p)||p[3] is <1 or >3||Value(p,8)==0)
            throw new InvalidDataException("Invalid memory RPC request");
        ulong offset=Value(p,16),count=Value(p,24);
        if(p[3]==2?(count==0||count>MaxChunk||offset>ulong.MaxValue-count):(offset!=0||count!=0))
            throw new InvalidDataException("Invalid memory RPC bounds");
    }
    internal static void ValidateResponse(ReadOnlySpan<byte> request,ReadOnlySpan<byte> response)
    {
        ValidateRequest(request);
        if(response.Length<ResponseSize||response.Length>ResponseSize+MaxChunk||!Header(response)||response[3]>3)
            throw new InvalidDataException("Invalid memory RPC response");
        ulong n=Value(response,8);
        if(response[3]!=0)
        {
            if(response.Length!=ResponseSize||n!=0)throw new InvalidDataException("Invalid memory RPC error");
            return;
        }
        if(request[3]==2)
        {
            if(n!=Value(request,24)||response.Length!=ResponseSize+(int)n)
                throw new InvalidDataException("Invalid memory RPC payload size");
        }
        else if(response.Length!=ResponseSize||(request[3]==3&&n!=0)||(request[3]==1&&n==0))
            throw new InvalidDataException("Invalid memory RPC response value");
    }
    // Callers must serialize exchanges and own cancellation/connection
    // lifetime. If an exchange fails, abandon the connection.
    internal static async Task<byte[]> ExchangeAsync(DesktopRepChannel channel,byte[] request,CancellationToken ct)
    {
        ValidateRequest(request);
        await channel.SendPublicBytesAsync(request,RequestSize,ct);
        var response=await channel.ReadPublicBytesAsync(-1,ResponseSize+MaxChunk,ct);
        ValidateResponse(request,response);return response;
    }
    // Dedicated ordered session. Up to 16 small requests are written
    // ahead while a single reader drains the bounded responses. No new
    // wire format; the server repeatedly calls ServeOneAsync in order.
    internal static async Task<byte[][]> ExchangeWindowAsync(DesktopRepChannel channel,
        IReadOnlyList<byte[]> requests,CancellationToken ct)
    {
        if(requests.Count is <1 or >16)throw new InvalidDataException("Invalid memory window");
        foreach(var request in requests)ValidateRequest(request);
        if(requests.Count>1&&requests.Any(p=>p[3]!=2))throw new InvalidDataException("Only reads may be pipelined");
        var frames=requests.Select(p=>(byte[])p.Clone()).ToArray();
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(ct);
        async Task Write()
        {
            try{foreach(var p in frames)await channel.SendPublicBytesAsync(p,RequestSize,stop.Token);}
            catch{stop.Cancel();throw;}
        }
        async Task<byte[][]> Read()
        {
            try{
                var replies=new byte[frames.Length][];
                for(int i=0;i<frames.Length;i++){
                    replies[i]=await channel.ReadPublicBytesAsync(-1,ResponseSize+MaxChunk,stop.Token);
                    ValidateResponse(frames[i],replies[i]);
                }
                return replies;
            }catch{stop.Cancel();throw;}
        }
        var writer=Write();var reader=Read();
        await Task.WhenAll(writer,reader);
        return await reader;
    }
    // Authorization is checked before and after dispatch. The native owner
    // must recheck lease rights while handling the request. Revocation cannot
    // recall bytes already transmitted. No peer identity comes from the frame.
    internal static async Task ServeOneAsync(DesktopRepChannel channel,
        Func<string,CancellationToken,ValueTask> require,
        Func<string,byte[],CancellationToken,ValueTask<byte[]>> dispatch,CancellationToken ct)
    {
        await require(channel.PeerId,ct);
        var request=await channel.ReadPublicBytesAsync(RequestSize,RequestSize,ct);
        ValidateRequest(request);await require(channel.PeerId,ct);
        var response=await dispatch(channel.PeerId,request,ct);
        ValidateResponse(request,response);await require(channel.PeerId,ct);
        await channel.SendPublicBytesAsync(response,ResponseSize+MaxChunk,ct);
    }
}
