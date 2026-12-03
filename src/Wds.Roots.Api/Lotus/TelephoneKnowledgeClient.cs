using System.Net.Http.Json;

namespace Wds.Roots.Api.Lotus;
public static class TelephoneKnowledgeClient
{
    public static async Task<TelephoneEvidence[]> LookupAsync(string topic,string[] peers,CancellationToken ct)
    {
        string token=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
        using var client=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){Timeout=TimeSpan.FromSeconds(15)};
        using var request=new HttpRequestMessage(HttpMethod.Post,LotusNodeInstance.AdminBase+"lotus/axon/knowledge")
        {Content=JsonContent.Create(new TelephoneKnowledgeRequest(topic,peers))};
        request.Headers.Add("X-SixStars-Token",token);
        using var response=await client.SendAsync(request,ct);response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<TelephoneEvidence[]>(cancellationToken:ct)??[];
    }
}
