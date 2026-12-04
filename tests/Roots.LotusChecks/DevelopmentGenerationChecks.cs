using System.Text.Json;
using Wds.Roots.Api.Lotus;

internal static class DevelopmentGenerationChecks
{
    static void Check(bool ok,string detail)
    {if(!ok)throw new Exception("Development generation: "+detail);}
    static string Rejected(Action action)
    {
        try{action();}catch(DevelopmentGenerationException e){return e.Message;}
        throw new Exception("Incomplete native generation accepted.");
    }
    static JsonElement Parse(string json)
    {using var document=JsonDocument.Parse(json);return document.RootElement.Clone();}
    internal static void Run()
    {
        foreach(string op in DevelopmentOperations.Catalog.Prepend(DevelopmentOperations.Understand)){
            var budget=DevelopmentBudget.For(op);
            Check(budget.AnswerTokens==-1&&budget.FocusTokens==-1,"all operations generate to native stop");
        }
        Check(DevelopmentGenerationPolicy.RequireContext(3900,4096,"selector")==195,
            "no artificial 256 or 1024 token reserve");
        Check(Rejected(()=>DevelopmentGenerationPolicy.RequireContext(4095,4096,"selector")).Contains("prompt=4095"),
            "physical context error identifies actual tokens");
        DevelopmentGenerationPolicy.RequireNativeStop(Parse("""{"stop_type":"eos"}"""),900,4096,1700);
        DevelopmentGenerationPolicy.RequireNativeStop(Parse("""{"stop_type":"word"}"""),900,4096,1700);
        Check(Rejected(()=>DevelopmentGenerationPolicy.RequireNativeStop(Parse("""{"stop_type":"limit"}"""),
            900,4096,3195)).Contains("generated=3195"),"native limit rejected before tool parsing");
        _=Rejected(()=>DevelopmentGenerationPolicy.RequireNativeStop(Parse("{}"),900,4096,20));
        var response=Parse("""{"usage":{"prompt_tokens":800,"completion_tokens":1024},"choices":[{"finish_reason":"tool_calls","message":{"tool_calls":[]}}]}""");
        Check(DevelopmentGenerationPolicy.RequireChatStop(response,response.GetProperty("choices")[0],
            800,4096,"FunctionGemma",allowTools:true)==1024,"selector may naturally finish after more than 256 tokens");
        _=Rejected(()=>DevelopmentGenerationPolicy.RequireChatStop(response,response.GetProperty("choices")[0],
            800,4096,"Spark",allowTools:false));
        var partial=Parse("""{"usage":{"prompt_tokens":800,"completion_tokens":3296},"choices":[{"finish_reason":"length","message":{"tool_calls":[{"type":"function"}]}}]}""");
        string error=Rejected(()=>DevelopmentGenerationPolicy.RequireChatStop(partial,partial.GetProperty("choices")[0],
            800,4096,"FunctionGemma",allowTools:true));
        Check(error.Contains("finish_reason=length")&&error.Contains("generated=3296")&&error.Contains("max_tokens=-1"),
            "partial tool calls cannot be accepted");
        _=Rejected(()=>DevelopmentGenerationPolicy.RequireChatStop(Parse("{}"),Parse("""{"finish_reason":"stop"}"""),
            800,4096,"Spark"));
        Console.WriteLine("Development generation checks passed.");
    }
}
