// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Binary;

namespace Wds.Roots.Host;

// Run only after a mutually negotiated bind on the existing REP/TLS channel.
// Role ordering is the same for Android and desktop, with one frame each.
internal static class DesktopPublicFootprintExchange
{
    internal static async Task<PublicMeshFootprint> ExchangeAsync(DesktopRepChannel channel,ECDsa key,
        IEnumerable<string> publicLinks,bool client,Action require,CancellationToken ct,bool relayAllowed=false)
    {
        var own=PublicMeshFootprint.Sign(key,publicLinks,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds(),relayAllowed);
        require();
        if(client)await channel.SendPublicBytesAsync(own,PublicMeshFootprint.MaxBytes,ct);
        var received=await channel.ReadPublicBytesAsync(-1,PublicMeshFootprint.MaxBytes,ct);
        var card=PublicMeshFootprint.Verify(received,channel.PeerId,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        require();
        if(!client)await channel.SendPublicBytesAsync(own,PublicMeshFootprint.MaxBytes,ct);
        require();
        return card;
    }
    internal static async Task<PublicMeshFootprint[]> ExchangeDirectoryAsync(DesktopRepChannel channel,
        IEnumerable<PublicMeshFootprint> cards,bool client,Action require,CancellationToken ct)
    {
        byte[] own=PublicDirectoryBatch.Encode(cards,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        require();
        if(client)await channel.SendPublicBytesAsync(own,PublicDirectoryBatch.MaxBytes,ct);
        var bytes=await channel.ReadPublicBytesAsync(-1,PublicDirectoryBatch.MaxBytes,ct);
        var received=PublicDirectoryBatch.Read(bytes,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        require();
        if(!client)await channel.SendPublicBytesAsync(own,PublicDirectoryBatch.MaxBytes,ct);
        return received;
    }
}
