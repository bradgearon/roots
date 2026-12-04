// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.RegularExpressions;

namespace Wds.Roots.Host;

// Owner-approved exact public HTTPS documents. Model selects an index and
// searches locally in the response; it cannot supply a URL, query parameter,
// credential, redirect destination, request body, or private network target.
internal sealed class DevelopmentDocumentation : IDisposable
{
    const int ByteLimit=512*1024;
    readonly string[] sources;
    readonly Dictionary<int,string> cache=new();
    readonly HttpClient http;
    internal DevelopmentDocumentation(string[] sources)
    {
        this.sources=sources.ToArray();
        var handler=new SocketsHttpHandler{
            AllowAutoRedirect=false,UseProxy=false,UseCookies=false,
            ConnectCallback=ConnectPublicAsync,
            AutomaticDecompression=DecompressionMethods.GZip|DecompressionMethods.Deflate
        };
        http=new HttpClient(handler){Timeout=TimeSpan.FromSeconds(15)};
    }
    internal int Count=>sources.Length;

    // The same checked address is used for the socket (no second DNS
    // resolution). TLS still verifies the original hostname.
    static async ValueTask<Stream> ConnectPublicAsync(SocketsHttpConnectionContext context,CancellationToken ct)
    {
        var addresses=await Dns.GetHostAddressesAsync(context.DnsEndPoint.Host,ct);
        foreach(var address in addresses.Where(PublicAddress)){
            var socket=new Socket(address.AddressFamily,SocketType.Stream,ProtocolType.Tcp);
            try{
                await socket.ConnectAsync(new IPEndPoint(address,context.DnsEndPoint.Port),ct);
                return new NetworkStream(socket,ownsSocket:true);
            }catch(SocketException){socket.Dispose();}
            catch{socket.Dispose();throw;}
        }
        throw new IOException("Documentation destination is not a reachable public address.");
    }
    static bool PublicAddress(IPAddress address)
    {
        if(address.IsIPv4MappedToIPv6)address=address.MapToIPv4();
        if(IPAddress.IsLoopback(address))return false;
        var b=address.GetAddressBytes();
        if(b.Length==4)
            return b[0] is >0 and <224&&b[0]!=10&&b[0]!=127&&
                !(b[0]==169&&b[1]==254)&&!(b[0]==172&&b[1] is >=16 and <=31)&&
                !(b[0]==192&&b[1] is 0 or 168)&&!(b[0]==100&&b[1] is >=64 and <=127)&&
                !(b[0]==198&&b[1] is 18 or 19);
        // Permit ordinary global-unicast IPv6 only. Exclude transition and
        // documentation ranges, local, mapped, multicast and NAT64 prefixes.
        return b.Length==16&&(b[0]&0xe0)==0x20&&
            !(b[0]==0x20&&b[1]==0x01)&&!(b[0]==0x20&&b[1]==0x02);
    }

    internal async Task<string> FindAsync(int index,string? query,CancellationToken ct)
    {
        if(index<0||index>=sources.Length||query is {Length:>120})
            throw new ArgumentException("Select an approved documentation index and short query.");
        if(!cache.TryGetValue(index,out string? text)){
            using var response=await http.GetAsync(sources[index],HttpCompletionOption.ResponseHeadersRead,ct);
            response.EnsureSuccessStatusCode();
            string type=response.Content.Headers.ContentType?.MediaType??"";
            if(!type.StartsWith("text/",StringComparison.OrdinalIgnoreCase)&&type!="application/json"&&type!="application/xml")
                throw new IOException("Documentation must be textual.");
            if(response.Content.Headers.ContentLength>ByteLimit)throw new IOException("Documentation response exceeds the byte limit.");
            using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
            deadline.CancelAfter(TimeSpan.FromSeconds(15));
            await using var input=await response.Content.ReadAsStreamAsync(deadline.Token);
            using var buffer=new MemoryStream();
            byte[] chunk=new byte[8192];
            while(true){
                int n=await input.ReadAsync(chunk.AsMemory(),deadline.Token);
                if(n==0)break;
                if(buffer.Length+n>ByteLimit)throw new IOException("Documentation response exceeds the byte limit.");
                buffer.Write(chunk,0,n);
            }
            text=Encoding.UTF8.GetString(buffer.ToArray());
            if(type.Equals("text/html",StringComparison.OrdinalIgnoreCase)){
                text=Regex.Replace(text,@"<(script|style|noscript)\b[^>]*>[\s\S]*?</\1\s*>"," ",
                    RegexOptions.IgnoreCase,TimeSpan.FromSeconds(1));
                text=WebUtility.HtmlDecode(Regex.Replace(text,@"<[^>]+>"," ",RegexOptions.None,TimeSpan.FromSeconds(1)));
            }
            text=Regex.Replace(text,@"\s+"," ",RegexOptions.None,TimeSpan.FromSeconds(1));
            cache.Add(index,text);
        }
        int at=string.IsNullOrWhiteSpace(query)?0:text.IndexOf(query,StringComparison.OrdinalIgnoreCase);
        if(at<0)return "Source "+index+": exact term not found.";
        int start=Math.Max(0,at-250);
        return "Source "+index+" ("+sources[index]+") excerpt: "+text.Substring(start,Math.Min(1400,text.Length-start));
    }
    public void Dispose()=>http.Dispose();
}
