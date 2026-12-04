// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;
using System.Text.RegularExpressions;

namespace Wds.Roots.Host;

// Owner-approved exact public HTTPS documents. Model selects an index and
// searches locally in the response; it cannot supply a URL, query parameter,
// credential, redirect destination, request body, or private network target.
internal sealed class DevelopmentDocumentation : IDisposable
{
    const int ByteLimit=512*1024;
    readonly List<string> sources;
    readonly bool discover;
    int searches;
    internal Action? Persist {get;set;}
    internal int Searches=>searches;
    internal string[] Sources=>sources.ToArray();
    readonly Dictionary<int,string> cache=new();
    readonly HttpClient http;
    internal DevelopmentDocumentation(string[] sources,bool discover=false,int retainedSearches=0,string[]? retainedSources=null)
    {
        if(retainedSearches is <0 or >6||retainedSources is {Length:>24}||
            (!discover&&(retainedSearches!=0||retainedSources!=null&&!retainedSources.SequenceEqual(sources)))||
            retainedSources!=null&&!retainedSources.Take(sources.Length).SequenceEqual(sources))
            throw new InvalidDataException("Retained documentation state.");
        if(retainedSources!=null)foreach(var extra in retainedSources.Skip(sources.Length))
            if(!Uri.TryCreate(extra,UriKind.Absolute,out var uri)||uri.Scheme!=Uri.UriSchemeHttps||!uri.IsDefaultPort||
                !string.IsNullOrEmpty(uri.UserInfo)||!uri.Host.Equals("learn.microsoft.com",StringComparison.OrdinalIgnoreCase)||
                !uri.AbsolutePath.StartsWith("/en-us/",StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Retained documentation origin.");
        this.sources=(retainedSources??sources).ToList();this.discover=discover;searches=retainedSearches;
        var handler=new SocketsHttpHandler{
            AllowAutoRedirect=false,UseProxy=false,UseCookies=false,
            ConnectCallback=ConnectPublicAsync,
            AutomaticDecompression=DecompressionMethods.GZip|DecompressionMethods.Deflate
        };
        http=new HttpClient(handler){Timeout=TimeSpan.FromSeconds(15)};
    }
    internal int Count=>sources.Count;
    internal bool CanDiscover=>discover;
    internal static string PublicQuery(string? value)
    {
        string query=value?.Trim()??"";
        if(query.Length is <1 or >80||query.Any(c=>!char.IsAsciiLetterOrDigit(c)&&c is not (' ' or '.' or '_' or '-' or '+' or '#'))||
            !query.Any(char.IsAsciiLetterOrDigit)||query.Split(' ',StringSplitOptions.RemoveEmptyEntries).Any(x=>x.Length>60))
            throw new ArgumentException("Use short public technical search terms, not source code, secrets, paths or URLs.");
        return query;
    }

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

    async Task<(string Text,string Type)> FetchAsync(string url,CancellationToken ct)
    {
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(TimeSpan.FromSeconds(15));
        using var response=await http.GetAsync(url,HttpCompletionOption.ResponseHeadersRead,deadline.Token);
        response.EnsureSuccessStatusCode();
        string type=response.Content.Headers.ContentType?.MediaType??"";
        if(!type.StartsWith("text/",StringComparison.OrdinalIgnoreCase)&&type!="application/json"&&type!="application/xml")
            throw new IOException("Documentation must be textual.");
        if(response.Content.Headers.ContentLength>ByteLimit)throw new IOException("Documentation response exceeds the byte limit.");
        await using var input=await response.Content.ReadAsStreamAsync(deadline.Token);
        using var buffer=new MemoryStream();
        byte[] chunk=new byte[8192];
        while(true){
            int n=await input.ReadAsync(chunk.AsMemory(),deadline.Token);
            if(n==0)break;
            if(buffer.Length+n>ByteLimit)throw new IOException("Documentation response exceeds the byte limit.");
            buffer.Write(chunk,0,n);
        }
        return(Encoding.UTF8.GetString(buffer.ToArray()),type);
    }

    // Opt-in adapter for Microsoft Learn's public search interface. Search
    // hits are untrusted leads, not verified API contracts. Keep destination
    // and origin fixed, and never follow redirects to other hosts.
    internal async Task<DevelopmentDocumentHit[]> DiscoverAsync(string? query,CancellationToken ct)
    {
        if(!discover)throw new ArgumentException("Public documentation discovery was not authorized.");
        string terms=PublicQuery(query);
        if(searches>=6)throw new ArgumentException("Public documentation search budget exhausted.");
        searches++;Persist?.Invoke();
        var fetched=await FetchAsync("https://learn.microsoft.com/api/search?locale=en-us&%24top=4&search="+Uri.EscapeDataString(terms),ct);
        using var json=JsonDocument.Parse(fetched.Text);
        if(!json.RootElement.TryGetProperty("results",out var results)||results.ValueKind!=JsonValueKind.Array)
            throw new InvalidDataException("Documentation search response format changed.");
        var hits=new List<DevelopmentDocumentHit>();
        static string Field(JsonElement element,string field,int max){
            string v=element.TryGetProperty(field,out var p)&&p.ValueKind==JsonValueKind.String?p.GetString()??"":"";
            return v.Length<=max?v:v[..max];
        }
        foreach(var hit in results.EnumerateArray().Take(8)){
            if(hit.ValueKind!=JsonValueKind.Object)continue;
            string url=Field(hit,"url",1000);
            if(!Uri.TryCreate(url,UriKind.Absolute,out var uri)||uri.Scheme!=Uri.UriSchemeHttps||
                !uri.IsDefaultPort||!string.IsNullOrEmpty(uri.UserInfo)||
                !uri.Host.Equals("learn.microsoft.com",StringComparison.OrdinalIgnoreCase)||
                !uri.AbsolutePath.StartsWith("/en-us/",StringComparison.OrdinalIgnoreCase))continue;
            var canonical=new UriBuilder(uri){Fragment=""}.Uri.AbsoluteUri;
            int index=sources.FindIndex(x=>x==canonical);
            if(index<0){
                if(sources.Count>=24)continue;
                index=sources.Count;sources.Add(canonical);
            }
            hits.Add(new(index,Field(hit,"title",160),canonical,Field(hit,"description",240)));
            if(hits.Count>=4)break;
        }
        Persist?.Invoke();return hits.ToArray();
    }

    internal async Task<string> FindAsync(int index,string? query,CancellationToken ct)
    {
        if(index<0||index>=sources.Count||query is {Length:>120})
            throw new ArgumentException("Select an approved documentation index and short query.");
        if(!cache.TryGetValue(index,out string? text)){
            var fetched=await FetchAsync(sources[index],ct);
            text=fetched.Text;
            if(fetched.Type.Equals("text/html",StringComparison.OrdinalIgnoreCase)){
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
