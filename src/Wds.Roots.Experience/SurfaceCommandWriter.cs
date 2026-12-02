// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Both live translation results and Experience policy use the same native
// stdin pipe. Serialize complete commands; one lane never closes the other.
internal sealed class SurfaceCommandWriter(StreamWriter writer,bool binary=false)
{
    private readonly SemaphoreSlim gate=new(1,1);

    internal bool Binary=>binary;
    public async Task SendBinaryAsync(byte[] frame,CancellationToken ct)
    {
        if(!binary)throw new InvalidOperationException("Binary native pipe not selected.");
        _=Wds.Roots.Api.Surface.SurfaceNativePipe.Type(frame);
        await gate.WaitAsync(ct);
        try{await writer.BaseStream.WriteAsync(frame,ct);await writer.BaseStream.FlushAsync(ct);}
        finally{gate.Release();}
    }
    public async Task SendAsync(string line,CancellationToken ct)
    {
        if(binary){
            if(!line.StartsWith("E\t",StringComparison.Ordinal))throw new InvalidOperationException("Legacy command on binary pipe.");
            await SendBinaryAsync(Wds.Roots.Api.Surface.SurfaceNativePipe.EncodeEpoch(line[2..]),ct);return;
        }
        int limit=line.StartsWith("B\t",StringComparison.Ordinal)?262144:
            line.StartsWith("C\t",StringComparison.Ordinal)?32771:16500;
        if(line.Contains('\r')||line.Contains('\n')||line.Length>limit)
            throw new ArgumentException("Invalid Surface command.");
        await gate.WaitAsync(ct);
        try{
            await writer.WriteLineAsync(line.AsMemory(),ct);
            await writer.FlushAsync(ct);
        }finally{gate.Release();}
    }
}
