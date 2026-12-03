// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;
using System.Text.Json;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// One provider adapter in the service layer; never advertise a local file,
// URL or arbitrary model identifier supplied by a remote Lotus member.
internal static class HostedAxonIntelligence
{
    static readonly HttpClient Client=new(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false})
        {Timeout=Timeout.InfiniteTimeSpan,MaxResponseContentBufferSize=256*1024};
    static readonly SemaphoreSlim Slot=new(1,1);
    static string Setting(string name,string legacy,string fallback)=>
        Environment.GetEnvironmentVariable(name) is {Length:>0} value?value:
        Environment.GetEnvironmentVariable(legacy) is {Length:>0} old?old:fallback;
    internal static async Task<AxonIntelligenceResponse> GenerateAsync(AxonIntelligenceRequest input,CancellationToken ct)
    {
        if(input.Model!=LotusIntelligenceModels.Gemma||input.Messages is not {Length:>0 and <=64}||
            input.MaxTokens is <1 or >1024||
            input.Messages.Any(m=>m==null||m.Role is not ("system" or "user" or "assistant")||
                string.IsNullOrWhiteSpace(m.Content)||m.Content.Length>32000||m.Content.Contains('\0'))||
            input.Messages.Sum(m=>(long)m.Content.Length)>32000)
            throw new ArgumentException("Invalid hosted intelligence request.");
        string endpoint=Setting("ROOTS_GEMMA_URL","ROOTS_TELEPHONE_MODEL_URL","http://127.0.0.1:8080/v1/chat/completions");
        string model=Setting("ROOTS_GEMMA_MODEL","ROOTS_TELEPHONE_MODEL",LotusIntelligenceModels.Gemma);
        if(!Uri.TryCreate(endpoint,UriKind.Absolute,out var uri)||!uri.IsLoopback||
            uri.Scheme is not ("http" or "https")||uri.UserInfo.Length!=0||uri.Fragment.Length!=0||
            model.Length>256||model.Any(char.IsControl))
            throw new InvalidOperationException("Invalid local Six Stars Gemma configuration.");
        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(TimeSpan.FromSeconds(50));
        await Slot.WaitAsync(deadline.Token);
        try
        {
            using var response=await Client.PostAsJsonAsync(uri,new{
                model,messages=input.Messages.Select(m=>new{role=m.Role,content=m.Content}).ToArray(),
                max_tokens=input.MaxTokens,temperature=0.25,stream=false
            },deadline.Token);
            response.EnsureSuccessStatusCode();
            using var doc=JsonDocument.Parse(await response.Content.ReadAsStringAsync(deadline.Token));
            var root=doc.RootElement;
            if(!root.TryGetProperty("model",out var actual)||actual.ValueKind!=JsonValueKind.String||actual.GetString()!=model||
                !root.TryGetProperty("choices",out var choices)||choices.ValueKind!=JsonValueKind.Array||choices.GetArrayLength()!=1||
                !choices[0].TryGetProperty("message",out var message)||!message.TryGetProperty("content",out var content)||
                content.ValueKind!=JsonValueKind.String)
                throw new InvalidDataException("Six Stars Gemma response or model identity mismatch.");
            string text=content.GetString()?.Trim()??"";
            if(text.Length==0||text.Length>12000||text.Contains('\0'))throw new InvalidDataException("Invalid Gemma output.");
            return new(input.Model,text);
        }
        finally{Slot.Release();}
    }
}
