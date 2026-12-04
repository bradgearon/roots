// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Linked into the host and SDK so framing cannot diverge.
using System.Buffers.Binary;
using System.Text.Json;

namespace Wds.Roots.Client;
internal static class BrainPipeWire
{
    internal const int MaxFrame=4096;
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    internal static string Name(int adminPort)=>FormattableString.Invariant($"Wds.Roots.Astro.Brain.v2.{adminPort}");
    internal static async Task WriteAsync<T>(Stream stream,T message,CancellationToken ct)
    {
        byte[] body=JsonSerializer.SerializeToUtf8Bytes(message,Json);
        if(body.Length is <1 or >MaxFrame)throw new InvalidDataException("Astro frame too large.");
        byte[] prefix=new byte[4];BinaryPrimitives.WriteInt32LittleEndian(prefix,body.Length);
        await stream.WriteAsync(prefix,ct).ConfigureAwait(false);
        await stream.WriteAsync(body,ct).ConfigureAwait(false);
        await stream.FlushAsync(ct).ConfigureAwait(false);
    }
    internal static async Task<T?> ReadAsync<T>(Stream stream,CancellationToken ct) where T:class
    {
        byte[] prefix=new byte[4];
        if(await stream.ReadAsync(prefix.AsMemory(0,1),ct).ConfigureAwait(false)==0)return null;
        await stream.ReadExactlyAsync(prefix.AsMemory(1,3),ct).ConfigureAwait(false);
        int n=BinaryPrimitives.ReadInt32LittleEndian(prefix);
        if(n is <1 or >MaxFrame)throw new InvalidDataException("Invalid Astro frame length.");
        byte[] body=new byte[n];await stream.ReadExactlyAsync(body,ct).ConfigureAwait(false);
        return JsonSerializer.Deserialize<T>(body,Json)??throw new InvalidDataException("Missing Astro frame.");
    }
}
