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

    var speech=new RootsSpeechClient(sdk);
    if(speech.TranscriptionEndpoint.AbsoluteUri!="http://127.0.0.1:8324/api/tree/v1/lotus/axon/speech/transcribe"||
        speech.SynthesisBase.AbsoluteUri!="http://127.0.0.1:8324/api/tree/v1/lotus/axon/speech/tts/")
        throw new Exception("Speech SDK did not preserve the local node slot.");
    using var asrTransport=new Fake();
    using var asr=speech.CreateTranscriptionHttpClient(asrTransport);
    using var utterance=await asr.PostAsync(speech.TranscriptionEndpoint,new StringContent("fixture"));
    if(asrTransport.Count!=1)throw new Exception("Whisper was not routed.");
    using var ttsTransport=new Fake();
    using var tts=speech.CreateSynthesisHttpClient(ttsTransport);
    using var health=await tts.GetAsync(new Uri(speech.SynthesisBase,"health"));
    using var voice=await tts.PostAsync(new Uri(speech.SynthesisBase,"v1/audio/voices"),new StringContent("{}"));
    using var speechRequest=new HttpRequestMessage(HttpMethod.Post,new Uri(speech.SynthesisBase,"v1/audio/speech")){Content=new StringContent("{}")};
    using var audio=await tts.SendAsync(speechRequest,HttpCompletionOption.ResponseHeadersRead);
    if(ttsTransport.Count!=3||await audio.Content.ReadAsStringAsync()!="data: [DONE]\n\n")
        throw new Exception("Speech SDK modified the streamed response.");

    async Task Reject(Func<Task> request)
    {
        try{await request();}
        catch(InvalidOperationException){return;}
        throw new Exception("Out-of-scope speech request accepted.");
    }
    await Reject(async()=>{using var r=await asr.PostAsync(new Uri(speech.SynthesisBase,"v1/audio/speech"),new StringContent("{}"));});
    await Reject(async()=>{using var r=await tts.PostAsync("http://127.0.0.1:8101/v1/audio/speech",new StringContent("{}"));});
    await Reject(async()=>{using var r=await tts.GetAsync(new Uri(speech.SynthesisBase,"health?unexpected=1"));});
    await Reject(async()=>{using var r=await tts.DeleteAsync(new Uri(speech.SynthesisBase,"v1/audio/voices"));});
    if(asrTransport.Count!=1||ttsTransport.Count!=3)throw new Exception("Speech credential escaped its capability.");
    Console.WriteLine("Roots chat and speech client checks passed.");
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
