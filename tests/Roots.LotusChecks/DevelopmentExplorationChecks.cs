using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class DevelopmentExplorationChecks
{
    static void Check(bool ok,string detail)
    {
        if(!ok)throw new Exception("Development exploration: "+detail);
    }
    static (string Text,PoeticMetrics Metrics) Reply(string text)=> (text,new PoeticMetrics(0,5,2,1,1));

    internal static async Task RunAsync()
    {
        string root=Path.Combine(Path.GetTempPath(),"roots-exploration-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var ct=CancellationToken.None;
        try{
            string source=Path.Combine(root,"empty");
            Directory.CreateDirectory(source);
            string run=Path.Combine(root,"run-empty");
            var request=new DevelopmentRequest(Guid.NewGuid(),source,"Create a reusable parser",true,["."]);
            var workspace=new DevelopmentWorkspace(source,run,request.Scope,ct);
            using var docs=new DevelopmentDocumentation([]);
            var runner=new DevelopmentRunner(request,workspace,docs,Path.Combine(run,"result.json"));
            int calls=0;
            await runner.ExecuteAsync(DevelopmentOperations.Understand,(prompt,limit,token)=>{
                calls++;
                Check(prompt.Contains("ZERO eligible files")&&prompt.Contains("Create a reusable parser")&&
                    !prompt.Contains("\"action\":\"list\""),"empty workspace has a finish-only prompt");
                return Task.FromResult(Reply("""{"action":"list","prefix":"."}"""));
            },ct);
            Check(calls==1&&runner.Understood&&runner.Understanding.Contains("No eligible source files")&&
                runner.Result().Events.Any(e=>e.Kind=="UnderstandingFallback")&&
                runner.Result().Persistence!.Cursor==null,"ignored finish instruction falls back honestly in one call");
            runner.SetPlan([DevelopmentOperations.Implement]);
            await runner.ExecuteAsync(DevelopmentOperations.Implement,(prompt,limit,token)=>{
                calls++;
                return Task.FromResult(Reply(calls switch{
                    2=>"""{"action":"list","prefix":"."}""",
                    3=>"""{"action":"create","path":"Parser.cs","text":"class Parser {}"}""",
                    4=>"""{"action":"finish","summary":"Created staged parser."}""",
                    _=>throw new Exception("Unexpected extra generation")
                }));
            },ct);
            Check(calls==4&&runner.Result().Changes.Single().Path=="Parser.cs"&&
                !File.Exists(Path.Combine(source,"Parser.cs")),"empty workspace supports authorized staged creation");

            source=Path.Combine(root,"existing");
            Directory.CreateDirectory(source);
            File.WriteAllText(Path.Combine(source,"Parser.cs"),"public class Parser { public int Value; }");
            run=Path.Combine(root,"run-existing");
            request=new DevelopmentRequest(Guid.NewGuid(),source,"Improve Parser",false,["."]);
            workspace=new DevelopmentWorkspace(source,run,request.Scope,ct);
            using var docs2=new DevelopmentDocumentation([]);
            runner=new DevelopmentRunner(request,workspace,docs2,Path.Combine(run,"result.json"));
            calls=0;
            await runner.ExecuteAsync(DevelopmentOperations.Understand,(prompt,limit,token)=>{
                calls++;
                if(calls==3)Check(prompt.Contains("public class Parser")&&prompt.Contains("Parser.cs"),
                    "duplicate discovery advances to verified source");
                if(calls==4){
                    Check(prompt.Contains("Exploration is finished")&&prompt.Contains("public class Parser")&&
                        !prompt.Contains("\"action\":\"list\""),"second repeat forces grounded synthesis");
                    return Task.FromResult(Reply("""{"action":"finish","summary":"Parser.cs declares Parser and Value."}"""));
                }
                // Null and dot prefixes, and changing memory, must not
                // circumvent the duplicate-query guard.
                return Task.FromResult(Reply(calls==1?
                    """{"action":"list","start":1,"count":10}""":
                    """{"action":"list","prefix":".","start":1,"count":10,"memory":"listing"}"""));
            },ct);
            Check(calls==4&&runner.Understood&&runner.Result().Events.Count(e=>e.Kind=="ToolSkipped")==2&&
                runner.Result().Events.Count(e=>e.Kind=="SourceEvidence")==1,
                "repeated listing cannot exhaust understanding budget");
            Check(runner.Result().Persistence!.Cursor==null,"completed synthesis clears cursor");

            // Even a file with one very long line remains inspectable by
            // the host's bounded verified excerpt, not a fake empty listing.
            source=Path.Combine(root,"longline");
            Directory.CreateDirectory(source);
            File.WriteAllText(Path.Combine(source,"Parser.cs"),new string('x',7000));
            run=Path.Combine(root,"run-longline");
            workspace=new DevelopmentWorkspace(source,run,["."],ct);
            var excerpt=workspace.ReadUnderstandingExcerpt("Parser.cs");
            Check(excerpt.Text.Length==1000&&excerpt.Revision==workspace.Inventory().Single().Revision,
                "long source line returns bounded verified excerpt");
            Console.WriteLine("Development exploration checks passed.");
        }finally{Directory.Delete(root,true);}
    }
}
