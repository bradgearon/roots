using System.Net.Http.Json;

namespace Wds.Roots.Api.Lotus;
public static class TelephoneKnowledgeClient
{
    public static async Task<TelephoneEvidence[]> LookupAsync(string topic,string[] peers,CancellationToken ct)
    {
        string token=File.ReadAllText(Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Roots","translation-token.txt")).Trim();
        using var client=new HttpClient(new HttpClientHandler{UseProxy=false,AllowAutoRedirect=false}){Timeout=TimeSpan.FromSeconds(15)};
        using var request=new HttpRequestMessage(HttpMethod.Post,"http://127.0.0.1:8224/api/tree/v1/lotus/telephone/knowledge")
        {Content=JsonContent.Create(new TelephoneKnowledgeRequest(topic,peers))};
        request.Headers.Add("X-SixStars-Token",token);
        using var response=await client.SendAsync(request,ct);response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<TelephoneEvidence[]>(cancellationToken:ct)??[];
    }
}
