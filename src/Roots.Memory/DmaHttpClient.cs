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

/// <summary>Bounded HTTP ingress, using one or two reusable host buffers.
/// This is ordinary HTTP/TLS staging, not RDMA.</summary>
public sealed class DmaHttpClient(HttpClient client,DmaHeap heap)
{
    public async Task<DmaPayload> GetAsync(string url,long maxBytes,
        bool preferGpu=true,int chunkBytes=1<<20,CancellationToken cancellationToken=default,bool pipeline=true)
    {
        if(maxBytes<=0 || chunkBytes<=0 || chunkBytes>64<<20)
            throw new ArgumentOutOfRangeException(nameof(chunkBytes));
        using var response=await client.GetAsync(url,HttpCompletionOption.ResponseHeadersRead,cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();
        if(response.Content.Headers.ContentLength is long length && length>maxBytes)
            throw new IOException("HTTP payload exceeds limit");
        await using var stream=await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        return await ReceiveAsync(stream,maxBytes,preferGpu,chunkBytes,cancellationToken,pipeline).ConfigureAwait(false);
    }
    public async Task<DmaPayload> ReceiveAsync(Stream stream,long maxBytes,
        bool preferGpu=true,int chunkBytes=1<<20,CancellationToken cancellationToken=default,bool pipeline=true)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if(maxBytes<=0 || chunkBytes<=0 || chunkBytes>64<<20)
            throw new ArgumentOutOfRangeException(nameof(chunkBytes));
        var buffers=new List<DmaBuffer>();
        int slotSize=(int)Math.Min(chunkBytes,maxBytes);
        using var stop=CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        var staging=ArrayPool<byte>.Shared.Rent(slotSize);
        byte[]? spare=null;
        Task<int>? pending=null;
        long total=0;
        try {
            if(pipeline)spare=ArrayPool<byte>.Shared.Rent(slotSize);
            pending=FillAsync(stream,staging,slotSize,stop.Token);
            while(true){
                cancellationToken.ThrowIfCancellationRequested();
                int filled=await pending.ConfigureAwait(false);
                pending=null;
                if(filled==0)break;
                total+=filled;
                // Read one chunk ahead while Store copies the current chunk.
                // There is never more than one read in flight on the stream.
                int capacity=(int)Math.Min(chunkBytes,maxBytes-total);
                bool eof=filled<(int)Math.Min(chunkBytes,maxBytes-(total-filled));
                if(!eof && spare!=null && capacity>0)
                    pending=FillAsync(stream,spare,capacity,stop.Token);
                var b=heap.Store(staging.AsSpan(0,filled),preferGpu);
                try{buffers.Add(b);}catch{b.Dispose();throw;}
                if(eof)break;
                if(capacity==0){
                    if(await stream.ReadAsync(staging.AsMemory(0,1),stop.Token).ConfigureAwait(false)!=0)
                        throw new IOException("Payload exceeds limit");
                    break;
                }
                if(spare!=null)(staging,spare)=(spare,staging);
                pending??=FillAsync(stream,staging,capacity,stop.Token);
            }
            cancellationToken.ThrowIfCancellationRequested();
            return new DmaPayload(buffers,total);
        } catch {
            try{stop.Cancel();}catch(AggregateException){}
            // A pending read must finish before its rented array is returned.
            if(pending!=null){try{await pending.ConfigureAwait(false);}catch{}}
            foreach(var b in buffers)b.Dispose();
            throw;
        } finally {
            ArrayPool<byte>.Shared.Return(staging,clearArray:true);
            if(spare!=null)ArrayPool<byte>.Shared.Return(spare,clearArray:true);
        }
    }
    private static async Task<int> FillAsync(Stream stream,byte[] slot,int capacity,CancellationToken ct)
    {
        int filled=0;
        while(filled<capacity){
            var n=await stream.ReadAsync(slot.AsMemory(filled,capacity-filled),ct).ConfigureAwait(false);
            if(n==0)break;
            filled+=n;
        }
        return filled;
    }
}
