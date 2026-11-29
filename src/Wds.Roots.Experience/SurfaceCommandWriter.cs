// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Both live translation results and Experience policy use the same native
// stdin pipe. Serialize complete commands; one lane never closes the other.
internal sealed class SurfaceCommandWriter(StreamWriter writer)
{
    private readonly SemaphoreSlim gate=new(1,1);

    public async Task SendAsync(string line,CancellationToken ct)
    {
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
