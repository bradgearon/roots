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
        int[] yes=[11,12,13],no=[11,14,13];
        Check(DevelopmentOperations.SelectorGrammar(yes,no)=="root ::= <[11]> <[12]> <[13]> | <[11]> <[14]> <[13]>","finite token grammar");
        Check(DevelopmentOperations.SelectorDecision(yes,yes,no,"word"),"complete call");
        Check(!DevelopmentOperations.SelectorDecision([11,14,13,99],yes,no,"eos"),"skip with native EOG");
        _=Rejected(()=>DevelopmentOperations.SelectorDecision([11,12],yes,no,"length"));
        try{_=DevelopmentOperations.SelectorDecision([11,12],yes,no,"eos");throw new Exception("Incomplete call accepted");}
        catch(InvalidDataException){}
        Check(DevelopmentOperations.SelectorFallback(true).SequenceEqual(new[]{DevelopmentOperations.Implement}),"authorized fallback");
        Check(DevelopmentOperations.SelectorFallback(false).SequenceEqual(new[]{DevelopmentOperations.Architecture}),"read-only fallback");
        // Real native failure: multiple concatenated reads, then a plan
        // and a finish, with an out-of-range requested line count.
        const string malformed="@@READ 1 100 project/CMakeLists.txt@@READ 1 100 project/_deps/script.cmake@@END\n\n@@PLAN\nUnverified plan.\n@@FINISH\nUnverified summary.\n@@END";
        var recovered=DevelopmentTextActionCodec.ParseSynthesis(malformed);
        Check(recovered.Action=="read"&&recovered.Path=="project/CMakeLists.txt"&&recovered.Start==1&&recovered.Count==60,
            "recover first bounded read; never finish from unread evidence");
        Check(DevelopmentTextActionCodec.TryRecoverRead(malformed,out var read)&&read?.Action=="read",
            "programming recovery can only read");
        Check(!DevelopmentTextActionCodec.TryRecoverRead("@@CREATE file.txt\nhello\n@@END",out _),
            "malformed write cannot enter recovery");
        Check(!DevelopmentTextActionCodec.TryRecoverRead("@@READ 0 100 file.txt@@END",out _),
            "invalid start rejected");
        try{_=DevelopmentTextActionCodec.Parse(malformed);throw new Exception("Malformed strict action accepted.");}
        catch(InvalidDataException){}
        try{_=DevelopmentTextActionCodec.ParseSynthesis("@@CREATE file.txt\nhello\n@@END");throw new Exception("Synthesis write accepted.");}
        catch(InvalidDataException){}
        Check(DevelopmentTextActionCodec.Parse("@@READ 1 50 project/CMakeLists.txt\n@@END").Count==50,
            "valid read remains unchanged");
        // A natural EOS after FINISH already delimits a complete summary.
        // This is deliberately not a recovery path for incomplete writes.
        const string finish="@@FINISH\nChatroom files created; build not run.";
        var finished=DevelopmentTextActionCodec.ParseCompleted(finish);
        Check(finished.Action=="finish"&&finished.Summary=="Chatroom files created; build not run.",
            "natural-stop finish requires no repeated generation");
        Check(finished==DevelopmentTextActionCodec.ParseCompleted(finish+"\n@@END"),"framed and unframed finish agree");
        Check(DevelopmentTextActionCodec.ParseSynthesis("@@PLAN\nCreate CMakeLists.txt and server.cpp").Action=="finish",
            "natural-stop plan accepted in synthesis");
        foreach(string invalid in new[]{"@@CREATE file.cpp\nint main() {}",
            "@@REPLACE file.cpp\n@@OLD\nold\n@@NEW\nnew","@@VALIDATE",
            "@@FINISH\n","@@FINISH\nDone\n@@CREATE file.cpp\nsource",
            "@@FINISH\nDone\n@@END\n@@FINISH\nAgain","@@PLAN\nNot a completion"}){
            try{_=DevelopmentTextActionCodec.ParseCompleted(invalid);throw new Exception("Incomplete or mixed action accepted: "+invalid);}
            catch(InvalidDataException){}
        }
        const string trailingFinish="## Chat App Implementation Complete\n\nTen files created. QUIC integration remains a placeholder.\n\n@@FINISH";
        var trailing=DevelopmentTextActionCodec.ParseCompleted(trailingFinish);
        Check(trailing.Action=="finish"&&trailing.Summary!.Contains("placeholder")&&!trailing.Summary.Contains("@@FINISH"),"explicit trailing finish preserves the outcome and limitations");
        Check(trailing==DevelopmentTextActionCodec.ParseCompleted(trailingFinish+"\n@@END"),"trailing finish with explicit end");
        Check(DevelopmentTextActionCodec.TryRecoverRead("@@READ src/message.h@@END",out var shorthand)&&
            shorthand?.Path=="src/message.h"&&shorthand.Start==1&&shorthand.Count==60,"bounded shorthand read");
        Check(!DevelopmentTextActionCodec.TryRecoverRead("@@READ src/message.h@@CREATE x.cpp",out _),"mixed shorthand cannot recover");
        Check(DevelopmentTextActionCodec.Parse("@@REPLAN\nPreserve saved files and finish the remaining edit.\n@@END").Query==
            "Preserve saved files and finish the remaining edit.","framed multiline replan reason");
        foreach(string invalid in new[]{"Plain prose without a completion marker","@@CREATE x.cpp\nsource\n@@FINISH",
            "Summary\n@@READ 1 60 x.cpp\n@@FINISH","Summary\n@@FINISH\n@@FINISH","@@FINISH\n@@END"}){
            try{_=DevelopmentTextActionCodec.ParseCompleted(invalid);throw new Exception("Ambiguous completion accepted: "+invalid);}
            catch(InvalidDataException){}
        }
        var batch=Wds.Roots.Host.DevelopmentRunner.ParseResidentBatch("@@READ_BATCH\n1 30 a.h\nb.h\n@@END");
        Check(batch.Length==2&&batch[0].Count==30&&batch[1].Path=="b.h","batched read ranges");
        Check(Wds.Roots.Host.DevelopmentRunner.ParseResidentAction("@@SEARCH_BATCH\nFoo\nBar\n@@END",true).Action=="search_batch","read-only batch");
        var writes=Wds.Roots.Host.DevelopmentRunner.ParseResidentBatch("@@CREATE_BATCH\n@@FILE a.h\nint a;\n@@FILE b.h\nint b;\n@@END");
        Check(writes.Length==2&&writes[1].Text=="int b;\n","framed independent creates");
        Check(Wds.Roots.Host.DevelopmentRunner.ParseResidentAction("<tool_call>CREATE a.cpp\nint a;\n@@END").Path=="a.cpp","complete Laguna header normalized locally");
        foreach(string invalid in new[]{"@@CREATE_BATCH\n@@FILE a.h\nint a;\n@@FILE a.h\nint b;\n@@END",
            "@@CREATE_BATCH\n@@FILE a.h\n@@CREATE b.h\nint b;\n@@END","@@READ_BATCH\nx.h\n@@END\n@@READ y.h",
            "<tool_call>CREATE a.cpp\nint a;","prose <tool_call>CREATE a.cpp\nint a;\n@@END"}){
            try{_=Wds.Roots.Host.DevelopmentRunner.ParseResidentAction(invalid);throw new Exception("Unsafe resident batch/action accepted: "+invalid);}
            catch(InvalidDataException){}
        }
        try{_=Wds.Roots.Host.DevelopmentRunner.ParseResidentAction("@@CREATE_BATCH\n@@FILE a.h\nint a;\n@@END",true);throw new Exception("Synthesis batch wrote");}
        catch(InvalidDataException){}
        Check(Wds.Roots.Host.DevelopmentRunner.PlannedPaths("1. **a.h** - interface\n2. **b.cpp** - implementation\nBuild: CMakeLists.txt").SequenceEqual(new[]{"a.h","b.cpp","CMakeLists.txt"}),"ordered plan queue");
        Check(Wds.Roots.Host.DevelopmentRunner.PlannedPaths("1. \x60src/quic_server.h/cpp\x60 - server\n2. \x60src/main.cpp\x60 - entry").SequenceEqual(new[]{"src/quic_server.h","src/quic_server.cpp","src/main.cpp"}),"paired header and implementation plan expansion");
        Console.WriteLine("Development generation checks passed.");
    }
}
