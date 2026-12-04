using System.Net;
using System.Net.Http.Headers;
using Wds.Roots.Client;

string root=Path.Combine(Path.GetTempPath(),"roots-client-"+Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(root);
try
{
    await File.WriteAllTextAsync(Path.Combine(root,"translation-token.txt"),"test-token");
    var sdk=new RootsChatClient(2,root);
    if(sdk.Endpoint.Port!=8324)throw new Exception("Wrong local instance.");
    using var transport=new Fake();
    using var client=sdk.CreateHttpClient(transport);
    using var request=new HttpRequestMessage(HttpMethod.Post,sdk.Endpoint){Content=new StringContent("{}")};
    request.Headers.Authorization=new AuthenticationHeaderValue("Bearer","old-provider-key");
    using var response=await client.SendAsync(request,HttpCompletionOption.ResponseHeadersRead);
    if(transport.Count!=1||await response.Content.ReadAsStringAsync()!="data: [DONE]\n\n")
        throw new Exception("Chat response was modified.");
    try{
        using var invalid=await client.PostAsync("http://127.0.0.1:8080/v1/chat/completions",new StringContent("{}"));
        throw new Exception("Direct provider access accepted.");
    }catch(InvalidOperationException){}
    if(transport.Count!=1)throw new Exception("Credential escaped the Axon route.");
    Console.WriteLine("Roots client checks passed.");
}
finally{Directory.Delete(root,true);}

sealed class Fake:HttpMessageHandler
{
    public int Count;
    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken ct)
    {
        Count++;
        if(request.Headers.Authorization!=null||request.Headers.GetValues("X-SixStars-Token").Single()!="test-token")
            throw new Exception("Incorrect credential scope.");
        return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK){Content=new StringContent("data: [DONE]\n\n")});
    }
}
