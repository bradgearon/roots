using System.Text;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class DevelopmentLotusChecks
{
    static void Require(bool condition,string message)
    {
        if(!condition)throw new Exception("Development check: "+message);
    }
    static void Reject<T>(Action act) where T:Exception
    {
        try{act();}catch(T){return;}
        throw new Exception("Expected "+typeof(T).Name);
    }

    internal static async Task RunAsync()
    {
        var root=Path.Combine(Path.GetTempPath(),"roots-development-check-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try{
            var source=Path.Combine(root,"source");
            Directory.CreateDirectory(Path.Combine(source,"src"));
            Directory.CreateDirectory(Path.Combine(source,"src",".git"));
            File.WriteAllText(Path.Combine(source,"src",".git","config"),"hidden");
            File.WriteAllText(Path.Combine(source,"src","secret.txt"),"private");
            File.WriteAllText(Path.Combine(source,"outside.cs"),"outside");
            var original=Path.Combine(source,"src","A.cs");
            File.WriteAllText(original,"class A {\r\n    int Value = 1;\r\n}\r\n",new UTF8Encoding(true));
            var originalBytes=File.ReadAllBytes(original);
            var run=Path.Combine(root,"run");
            var workspace=new DevelopmentWorkspace(source,run,["src"],CancellationToken.None);
            Require(workspace.Count==1,"only selected, permitted source");
            var read=workspace.Read("src/A.cs",1,10);
            Require(read.Text.Contains("Value = 1")&&read.Revision.Length==64,"read exact revision");
            Reject<ArgumentException>(()=>workspace.Read("../outside.cs",1,1));
            Reject<ArgumentException>(()=>workspace.Create("outside.cs","not authorized"));
            Reject<IOException>(()=>workspace.Replace("src/A.cs","bad","Value = 1","Value = 2"));
            Reject<IOException>(()=>workspace.Replace("src/A.cs",read.Revision,"missing","replacement"));
            var updated=workspace.Replace("src/A.cs",read.Revision,"Value = 1","Value = 2");
            Require(updated.Revision!=read.Revision,"edit changed revision");
            Reject<IOException>(()=>workspace.Replace("src/A.cs",read.Revision,"Value = 2","Value = 3"));
            Require(File.ReadAllBytes(original).SequenceEqual(originalBytes),"source remains untouched");
            var bytes=File.ReadAllBytes(Path.Combine(workspace.StagedPath,"src","A.cs"));
            Require(bytes.Take(3).SequenceEqual(new byte[]{0xef,0xbb,0xbf})&&Encoding.UTF8.GetString(bytes).Contains("\r\n"),"BOM and CRLF preserved");
            workspace.Create("src/B.cs","class B {}");
            Require(workspace.Changes().Length==2,"change manifest includes modified and new file");
            Reject<ArgumentException>(()=>workspace.Create("src/B.cs","overwrite"));
            var plan=DevelopmentOperations.Plan([DevelopmentOperations.Implement,DevelopmentOperations.Architecture],true);
            Require(plan.SequenceEqual(new[]{DevelopmentOperations.Understand,DevelopmentOperations.Architecture,DevelopmentOperations.Implement}),"canonical order");
            var request=new DevelopmentRequest(Guid.NewGuid(),source,"Improve reusable design",true,["src"]);
            using var documentation=new DevelopmentDocumentation([]);
            var journal=Path.Combine(run,"result.json");
            var runner=new DevelopmentRunner(request,workspace,documentation,journal);
            DevelopmentRunner.Generate Script(params string[] replies)
            {
                var queue=new Queue<string>(replies);
                return (prompt,limit,ct)=>{
                    Require(queue.Count>0,"script exhausted");
                    return Task.FromResult((queue.Dequeue(),new PoeticMetrics(0,5,2,1,1)));
                };
            }
            await runner.ExecuteAsync(DevelopmentOperations.Understand,Script(
                "{\"action\":\"finish\",\"summary\":\"Premature\"}",
                "{\"action\":\"read\",\"path\":\"src/A.cs\",\"start\":1,\"count\":5}",
                "{\"action\":\"finish\",\"summary\":\"Inspected src/A.cs\"}"),CancellationToken.None);
            runner.SetPlan([DevelopmentOperations.Implement,DevelopmentOperations.Architecture]);
            await runner.ExecuteAsync(DevelopmentOperations.Architecture,Script(
                "{\"action\":\"create\",\"path\":\"src/Denied.cs\",\"text\":\"class Denied {}\"}",
                "{\"action\":\"finish\",\"summary\":\"Reuse a shared contract\"}"),CancellationToken.None);
            Require(!File.Exists(Path.Combine(workspace.StagedPath,"src","Denied.cs")),"design is read only");
            await runner.ExecuteAsync(DevelopmentOperations.Implement,Script(
                "{\"action\":\"create\",\"path\":\"src/MissingText.cs\"}",
                "{\"action\":\"create\",\"path\":\"src/Reusable.cs\",\"text\":\"class Reusable {}\"}",
                "{\"action\":\"finish\",\"summary\":\"Created staged source; build not run\"}"),CancellationToken.None);
            runner.Finish("Completed","Scripted model-free test.");
            Require(File.Exists(journal)&&File.Exists(Path.Combine(workspace.StagedPath,"src","Reusable.cs")),"journal and staged implementation");
            Require(!File.Exists(Path.Combine(workspace.StagedPath,"src","MissingText.cs")),"missing content rejected");
            Require(File.ReadAllBytes(original).SequenceEqual(originalBytes),"original remains unchanged after complete run");
            await ValidationLoopAsync(root,source);
            await AdaptiveReasoningChecks.RunAsync();
            await DevelopmentPersistenceChecks.RunAsync();
            await DevelopmentIntegrationChecks.RunAsync();
            await DevelopmentExplorationChecks.RunAsync();
            DevelopmentGenerationChecks.Run();
        }finally{Directory.Delete(root,true);}
    }

    sealed class ScriptedValidator(DevelopmentWorkspace workspace):IDevelopmentValidator
    {
        internal int Calls{get;private set;}
        public Task<DevelopmentValidationReceipt> ValidateAsync(int attempt,CancellationToken ct)
        {
            ct.ThrowIfCancellationRequested();Calls++;
            string text=workspace.Read("src/A.cs",1,10).Text;
            bool good=!text.Contains("Value = 1",StringComparison.Ordinal);
            var steps=good?
                new[]{new DevelopmentValidationStep("build","Passed",0,1,"ok"),
                      new DevelopmentValidationStep("test","Passed",0,1,"ok")}:
                new[]{new DevelopmentValidationStep("build","Failed",1,1,"A.cs(2,5): error CS1002: repair Value"),
                      new DevelopmentValidationStep("test","Skipped",null,0,"Build failed")};
            return Task.FromResult(new DevelopmentValidationReceipt("fixture",workspace.Revision(true),attempt,steps,DateTimeOffset.UtcNow));
        }
    }

    static async Task ValidationLoopAsync(string root,string source)
    {
        string run=Path.Combine(root,"validation-run");
        File.WriteAllText(Path.Combine(source,"src","Fixture.csproj"),
            "<Project>\n  <ItemGroup>\n    <PackageReference Include=\"Fixture.Library\" Version=\"1.2.3\" />\n  </ItemGroup>\n</Project>\n");
        var workspace=new DevelopmentWorkspace(source,run,["src"],CancellationToken.None);
        var revision=workspace.Revision(true);
        var index=new DevelopmentWorkspaceIndex(workspace);
        var symbols=index.Symbols("A",6,CancellationToken.None);
        Require(symbols.Any(x=>x.Name=="A"&&x.Path=="src/A.cs"&&x.Line==1),"symbol index uses measured source lines");
        var dependencies=index.Dependencies("Fixture.Library",6,CancellationToken.None);
        Require(dependencies.Length==1&&dependencies[0].Declaration.Contains("1.2.3"),"dependency includes version evidence");
        var snapshot=Path.Combine(run,"validation-fixture");
        Require(workspace.MaterializeValidation(snapshot,CancellationToken.None)==revision,"validation snapshot correlated to manifest");
        Require(!File.Exists(Path.Combine(snapshot,"src","secret.txt"))&&!File.Exists(Path.Combine(snapshot,"outside.cs")),"validation sees only granted source");
        File.WriteAllText(Path.Combine(snapshot,"src","A.cs"),"not staged");
        Require(workspace.Revision(true)==revision,"validation snapshot cannot change stage revision");
        Directory.Delete(snapshot,true);

        var profile=new DevelopmentValidationProfile(Environment.ProcessPath!,
            "sha256:"+new string('a',64),new("/usr/bin/dotnet",["build","src/Fixture.csproj","--no-restore"]));
        profile.Validate();
        var argv=DevelopmentContainerValidator.Arguments(profile,Path.Combine(run,"validation-fixture"),
            "roots-dev-test",profile.Build);
        Require(argv.Contains("--network")&&argv[Array.IndexOf(argv,"--network")+1]=="none"&&
            argv.Contains("--read-only")&&argv.Contains("--pull")&&argv[Array.IndexOf(argv,"--pull")+1]=="never"&&
            argv.Contains("--cap-drop")&&argv.Contains("--user")&&argv.Contains("65534:65534")&&
            argv.Any(a=>a.StartsWith("type=bind,source=")&&a.EndsWith(",target=/input,readonly"))&&
            argv.Count(a=>a=="--mount")==1&&!argv.Contains("--privileged"),"validation launch confinement");
        Reject<ArgumentException>(()=>(profile with{ImageId="latest"}).Validate());
        Reject<ArgumentException>(()=>(profile with{DockerHost="tcp://example.com:2375"}).Validate());
        Reject<ArgumentException>(()=>DevelopmentContainerValidator.Arguments(profile,Path.Combine(run,"bad,source=x"),
            "roots-dev-test",profile.Build));
        Require(DevelopmentDocumentation.PublicQuery("C# File.Move API")=="C# File.Move API","public technical query");
        Reject<ArgumentException>(()=>DevelopmentDocumentation.PublicQuery("https://example.com/secret"));

        var request=new DevelopmentRequest(Guid.NewGuid(),source,"Fix Value and make the code reusable",true,["src"],ValidationProfile:"fixture");
        request.Validate();
        using var documentation=new DevelopmentDocumentation([]);
        try{await documentation.DiscoverAsync("File.Move",CancellationToken.None);throw new Exception("Expected discovery denial.");}
        catch(ArgumentException){}
        var validator=new ScriptedValidator(workspace);
        int knowledgeCalls=0;
        var runner=new DevelopmentRunner(request,workspace,documentation,Path.Combine(run,"result.json"),validator,
            (query,ct)=>{
                knowledgeCalls++;
                Require(query=="C# field initialization","scoped topic passed to knowledge adapter");
                return Task.FromResult(new[]{new TelephoneEvidence("local","fixture","digest","Use a valid field initializer.")});
            });
        var read=workspace.Read("src/A.cs",1,10);
        var replies=new Queue<string>([
            "{\"action\":\"symbols\",\"query\":\"A\",\"count\":1}",
            "{\"action\":\"read\",\"path\":\"src/A.cs\",\"start\":1,\"count\":5}",
            "{\"action\":\"knowledge\",\"query\":\"C# field initialization\"}",
            "{\"action\":\"finish\",\"summary\":\"Inspected the field and dependency declarations.\"}"
        ]);
        DevelopmentRunner.Generate script=(prompt,limit,ct)=>{
            Require(replies.Count>0,"script exhausted");
            return Task.FromResult((replies.Dequeue(),new PoeticMetrics(0,5,2,1,1)));
        };
        await runner.ExecuteAsync(DevelopmentOperations.Understand,script,CancellationToken.None);
        Require(knowledgeCalls==1&&runner.Result().Events.Any(e=>e.Kind=="Knowledge"),"knowledge result is retained");
        runner.SetPlan([DevelopmentOperations.Implement]);
        replies.Enqueue("{\"action\":\"finish\",\"summary\":\"Premature completion\"}");
        replies.Enqueue("{\"action\":\"finish\",\"summary\":\"Still failed\"}");
        replies.Enqueue("{\"action\":\"replace\",\"path\":\"src/A.cs\",\"revision\":\""+read.Revision+
            "\",\"oldText\":\"Value = 1\",\"newText\":\"Value = 2\"}");
        replies.Enqueue("{\"action\":\"validate\"}");
        replies.Enqueue("{\"action\":\"finish\",\"summary\":\"Repaired staged field.\"}");
        await runner.ExecuteAsync(DevelopmentOperations.Implement,script,CancellationToken.None);
        var verified=runner.Result().Validation!;
        Require(validator.Calls==2&&verified.Length==2&&!verified[0].Passed&&verified[1].Passed,
            "failed finish repairs and unchanged revision is not rebuilt");
        Require(verified[0].Revision!=verified[1].Revision&&verified[1].Revision==workspace.Revision(true),
            "only current revision can pass validation");
        var edited=workspace.Read("src/A.cs",1,10);
        workspace.Replace("src/A.cs",edited.Revision,"Value = 2","Value = 3");
        Reject<InvalidOperationException>(()=>runner.Finish("Completed","stale validation"));
        Require(File.ReadAllText(Path.Combine(source,"src","A.cs")).Contains("Value = 1"),"validation and repairs never change original source");
        workspace.Create("src/ReusableContract.cs","public interface ReusableContract {}");
        Require(index.Symbols("ReusableContract",4,CancellationToken.None).Any(x=>x.Name=="ReusableContract"),"index refreshes after edits");
    }

}
