// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// The inference adapter is the only code aware of the local Six Stars
// endpoint. Clients and peers carry logical model IDs, never URLs or files.
internal static class HostedCognitiveModel
{
    static string Setting(string key,string fallback)=>Environment.GetEnvironmentVariable(key) is {Length:>0} value?value:fallback;
    static Uri Endpoint()
    {
        string value=Setting("ROOTS_COGNITIVE_MODEL_URL",Setting("ROOTS_TELEPHONE_MODEL_URL","http://127.0.0.1:8080/v1/chat/completions"));
        if(!Uri.TryCreate(value,UriKind.Absolute,out var uri)||!uri.IsLoopback||uri.Scheme is not ("http" or "https")||
            uri.UserInfo.Length!=0||uri.Fragment.Length!=0)throw new InvalidOperationException("Six Stars model endpoint must be loopback.");
        return uri;
    }
    internal static bool Configured
    {
        get{try{_ = Endpoint();return Environment.GetEnvironmentVariable("ROOTS_COGNITIVE_GEMMA_DISABLED")!="1";}catch(InvalidOperationException){return false;}}
    }
    static readonly HttpClient Http=new(new HttpClientHandler{AllowAutoRedirect=false,UseProxy=false}){Timeout=Timeout.InfiniteTimeSpan};
    internal static async Task<string> CompleteAsync(PoeticBackend.Chat[] messages,CancellationToken ct)
    {
        if(!Configured)throw new InvalidOperationException("Six Stars Gemma is disabled or misconfigured.");
        using var request=new HttpRequestMessage(HttpMethod.Post,Endpoint()){
            Content=JsonContent.Create(new{
                model=Setting("ROOTS_COGNITIVE_MODEL",Setting("ROOTS_TELEPHONE_MODEL","six-stars-gemma4")),
                messages,temperature=0.25,max_tokens=768,stream=false
            })
        };
        using var response=await Http.SendAsync(request,HttpCompletionOption.ResponseHeadersRead,ct);
        if(!response.IsSuccessStatusCode)throw new IOException("Six Stars model returned HTTP "+(int)response.StatusCode+".");
        using var stream=await response.Content.ReadAsStreamAsync(ct);
        using var body=new MemoryStream();
        byte[] buffer=new byte[4096];int count;
        while((count=await stream.ReadAsync(buffer.AsMemory(),ct))>0){
            if(body.Length+count>256*1024)throw new InvalidDataException("Six Stars response exceeds bound.");
            body.Write(buffer,0,count);
        }
        body.Position=0;
        using var json=await JsonDocument.ParseAsync(body,cancellationToken:ct);
        var text=json.RootElement.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString();
        if(string.IsNullOrWhiteSpace(text)||text.Length>12000)throw new InvalidDataException("Missing or oversized Six Stars output.");
        return text;
    }
}
