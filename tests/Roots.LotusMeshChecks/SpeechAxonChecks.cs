using System.Text.Json.Nodes;
using Wds.Roots.Host;

internal static class SpeechAxonChecks
{
    internal static void Run()
    {
        var payload=DesktopMeshService.ValidateSpeechPayload(JsonNode.Parse("""
            {"input":"Hello","voice":"elusiaa","response_format":"pcm","language":"English","speed":1.15}
            """),SpeechAxonOperation.Synthesize);
        if(payload["response_format"]?.GetValue<string>()!="pcm"||payload["speed"]?.GetValue<double>()!=1.15)
            throw new Exception("Speech Axon modified native stream options.");
        var wav=new byte[44];
        "RIFF"u8.CopyTo(wav.AsSpan(0,4));
        "WAVE"u8.CopyTo(wav.AsSpan(8,4));
        var register=new JsonObject{["name"]="elusiaa",["wav_b64"]=Convert.ToBase64String(wav),["ref_text"]="Example"};
        DesktopMeshService.ValidateSpeechPayload(register,SpeechAxonOperation.RegisterVoice);
        void Reject(JsonNode? value,SpeechAxonOperation operation)
        {
            try{DesktopMeshService.ValidateSpeechPayload(value,operation);}
            catch(Exception e) when(e is ArgumentException or FormatException){return;}
            throw new Exception("Unexpected speech input accepted.");
        }
        Reject(JsonNode.Parse("""{"input":"Hello","voice":"elusiaa","response_format":"pcm","url":"http://example.invalid"}"""),SpeechAxonOperation.Synthesize);
        Reject(JsonNode.Parse("""{"input":"Hello","voice":"../voice","response_format":"pcm"}"""),SpeechAxonOperation.Synthesize);
        Reject(JsonNode.Parse("""{"input":"Hello","voice":"elusiaa","response_format":"mp3"}"""),SpeechAxonOperation.Synthesize);
        Reject(new JsonObject{["name"]="elusiaa",["wav_b64"]="invalid"},SpeechAxonOperation.RegisterVoice);
        Reject(new JsonObject{["name"]="elusiaa",["file"]="C:/private.wav"},SpeechAxonOperation.RegisterVoice);
        Console.WriteLine("Speech Axon payload and voice registration checks passed.");
    }
}
