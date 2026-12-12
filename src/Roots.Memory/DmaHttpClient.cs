using System.Buffers;
namespace Roots.Memory;

public sealed class DmaPayload : IDisposable
{
    private readonly DmaBuffer[] buffers;
    public long Length { get; }
    public IReadOnlyList<DmaBuffer> Segments { get; }
    internal DmaPayload(List<DmaBuffer> buffers,long length)
    { this.buffers=buffers.ToArray();Segments=Array.AsReadOnly(this.buffers);Length=length; }
    public void Dispose() { foreach(var b in buffers)b.Dispose(); }
}

/// <summary>Bounded HTTP ingress, using a single reusable host buffer.
/// This is ordinary HTTP/TLS staging, not RDMA.</summary>
public sealed class DmaHttpClient(HttpClient client,DmaHeap heap)
{
    public async Task<DmaPayload> GetAsync(string url,long maxBytes,
        bool preferGpu=true,int chunkBytes=1<<20,CancellationToken cancellationToken=default)
    {
        if(maxBytes<=0 || chunkBytes<=0 || chunkBytes>64<<20)
            throw new ArgumentOutOfRangeException(nameof(chunkBytes));
        using var response=await client.GetAsync(url,HttpCompletionOption.ResponseHeadersRead,cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        if(response.Content.Headers.ContentLength is long length && length>maxBytes)
            throw new IOException("HTTP payload exceeds limit");
        await using var stream=await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        return await ReceiveAsync(stream,maxBytes,preferGpu,chunkBytes,cancellationToken).ConfigureAwait(false);
    }
    public async Task<DmaPayload> ReceiveAsync(Stream stream,long maxBytes,
        bool preferGpu=true,int chunkBytes=1<<20,CancellationToken cancellationToken=default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if(maxBytes<=0 || chunkBytes<=0 || chunkBytes>64<<20)
            throw new ArgumentOutOfRangeException(nameof(chunkBytes));
        var buffers=new List<DmaBuffer>();
        var staging=ArrayPool<byte>.Shared.Rent((int)Math.Min(chunkBytes,maxBytes));
        long total=0;
        try {
            while(true){
                cancellationToken.ThrowIfCancellationRequested();
                int filled=0, capacity=(int)Math.Min(chunkBytes,maxBytes-total);
                if(capacity==0){
                    if(await stream.ReadAsync(staging.AsMemory(0,1),cancellationToken).ConfigureAwait(false)!=0)
                        throw new IOException("Payload exceeds limit");
                    break;
                }
                while(filled<capacity){
                    var n=await stream.ReadAsync(staging.AsMemory(filled,capacity-filled),cancellationToken).ConfigureAwait(false);
                    if(n==0)break;filled+=n;
                }
                if(filled==0)break;
                var b=heap.Allocate(filled);
                try {
                    b.Write(0,staging.AsSpan(0,filled));
                    if(preferGpu)b.TryPromote();
                    buffers.Add(b);
                } catch {b.Dispose();throw;}
                total+=filled;
                if(filled<capacity)break;
            }
            return new DmaPayload(buffers,total);
        } catch {foreach(var b in buffers)b.Dispose();throw;}
        finally {ArrayPool<byte>.Shared.Return(staging,clearArray:true);}
    }
}
