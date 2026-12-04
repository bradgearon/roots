using System.Text.Json.Nodes;
using Wds.Roots.Host;

internal static class ChatAxonChecks
{
    internal static void Run()
    {
        var normal=DesktopMeshService.ValidateChatPayload(JsonNode.Parse("""
            {"model":"local-model","messages":[{"role":"system","content":"Context"},{"role":"user","content":"Question"}],"temperature":0.65,"stream":true,"response_format":{"type":"json_object"}}
            """));
        if(normal.ContainsKey("max_tokens")||normal["stream"]?.GetValue<bool>()!=true||
            normal["response_format"]?["type"]?.GetValue<string>()!="json_object")
            throw new Exception("Chat Axon changed generation or response-format options.");
        var longOutput=DesktopMeshService.ValidateChatPayload(JsonNode.Parse("""
            {"messages":[{"role":"user","content":"Question"}],"max_tokens":16384}
            """));
        if(longOutput["max_tokens"]?.GetValue<int>()!=16384)
            throw new Exception("Chat Axon introduced a token cap.");
        void Reject(string input)
        {
            try{DesktopMeshService.ValidateChatPayload(JsonNode.Parse(input));}
            catch(ArgumentException){return;}
            throw new Exception("Unexpected chat input accepted.");
        }
        Reject("""{"url":"http://example.invalid","messages":[{"role":"user","content":"Question"}]}""");
        Reject("""{"messages":[{"role":"tool","content":"Question"}]}""");
        Reject("""{"messages":[{"role":"user","content":[{"type":"image_url"}]}]}""");
        Reject("""{"messages":[{"role":"user","content":"Question"}],"stream":"true"}""");
        Console.WriteLine("Chat Axon payload scope and generation options passed.");
    }
}
