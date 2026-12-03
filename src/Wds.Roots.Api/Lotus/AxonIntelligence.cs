// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Http.Json;

namespace Wds.Roots.Api.Lotus;

// Capability IDs are independent of provider URLs and device-local model paths.
public sealed record LotusModelOption(string Id,string Label,bool Selectable,bool NativeState=false)
{
    public override string ToString()=>Label;
}
public static class LotusIntelligenceModels
{
    public const string Gemma="six-stars-gemma4",Native="native-kv";
    public static LotusModelOption[] Catalog()=>
    [
        new(Gemma,"Gemma 4 · Six Stars backend",true),
        new("gemma-3-270m","Gemma 3 270M · Android model (not hosted)",false),
        new("qwen3.5-0.8b","Qwen3.5 0.8B · Android model (not hosted)",false),
        new("gemma-3-1b","Gemma 3 1B · Android model (not hosted)",false),
        new(Native,"Configured native KV model · experimental",true,true)
    ];
    // Existing journals and older clients continue to use their native model.
    public static bool Valid(string? id)=>id==null||id==Native||id==Gemma;
    public static bool Hosted(string? id)=>id==Gemma;
}
public sealed record AxonChatMessage(string Role,string Content);
public sealed record AxonIntelligenceRequest(string Model,AxonChatMessage[] Messages,int MaxTokens=768);
public sealed record AxonIntelligenceResponse(string Model,string Text);
public static class AxonIntelligenceClient
{
    // The UI/worker connects to its own Roots service, not a model server.
    public static async Task<AxonIntelligenceResponse> GenerateAsync(AxonIntelligenceRequest input,CancellationToken ct)
    {
        string token=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
        using var client=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false})
        {Timeout=TimeSpan.FromSeconds(60),MaxResponseContentBufferSize=256*1024};
        using var request=new HttpRequestMessage(HttpMethod.Post,LotusNodeInstance.AdminBase+"lotus/axon/intelligence")
        {Content=JsonContent.Create(input)};
        request.Headers.Add("X-SixStars-Token",token);
        using var response=await client.SendAsync(request,ct);
        response.EnsureSuccessStatusCode();
        var result=await response.Content.ReadFromJsonAsync<AxonIntelligenceResponse>(cancellationToken:ct);
        if(result==null||result.Model!=input.Model||string.IsNullOrWhiteSpace(result.Text)||result.Text.Length>12000)
            throw new InvalidDataException("Axon intelligence response mismatch.");
        return result;
    }
}
