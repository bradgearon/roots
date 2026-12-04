using System.Net;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class ResidentCognitiveChecks
{
    static void Check(bool condition,string message){if(!condition)throw new Exception(message);}
    sealed class Fixture:HttpMessageHandler
    {
        internal bool Busy,WrongModel,Truncate;
        internal int Completions;
        internal string LastPrompt="";
        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request,CancellationToken ct)
        {
            string path=request.RequestUri!.AbsolutePath;
            Check(request.RequestUri.Host=="127.0.0.1"&&request.RequestUri.Port==8080,"Resident service stays local.");
            object body;
            switch(path){
                case "/health":
                    if(Busy)return new(HttpStatusCode.ServiceUnavailable);
                    body=new{status="ok"};break;
                case "/v1/models":
                    body=new{data=new[]{new{id=ResidentCognitiveBackend.ModelFile}}};break;
                case "/props":
                    body=new{model_path=WrongModel?"unrelated.gguf":"U:\\six-stars-solution-2\\models\\llm\\"+ResidentCognitiveBackend.ModelFile,
                        model_alias=ResidentCognitiveBackend.ModelFile,total_slots=1,default_generation_settings=new{n_ctx=16384}};break;
                case "/apply-template":
                    using(var doc=JsonDocument.Parse(await request.Content!.ReadAsStringAsync(ct))){
                        LastPrompt=doc.RootElement.GetProperty("messages")[0].GetProperty("content").GetString()!;
                    }
                    body=new{prompt=LastPrompt};break;
                case "/tokenize":
                    body=new{tokens=new[]{1,2,3,4,5}};break;
                case "/completion":
                    using(var doc=JsonDocument.Parse(await request.Content!.ReadAsStringAsync(ct))){
                        var root=doc.RootElement;
                        Check(root.GetProperty("prompt").GetArrayLength()==5&&root.GetProperty("cache_prompt").GetBoolean(),"Use actual tokenized context.");
                        Check(!root.TryGetProperty("id_slot",out _),"Never hijack a Six Stars slot.");
                    }
                    Interlocked.Increment(ref Completions);
                    body=new{model=ResidentCognitiveBackend.ModelFile,content=LastPrompt.Contains("uppercase")?"OCEAN TIDE WAVE CORAL SHELL":"ocean tide wave coral shell",
                        truncated=Truncate,tokens_evaluated=5,timings=new{cache_n=2,prompt_n=3,predicted_n=5,prompt_ms=5d,predicted_ms=10d}};break;
                default:throw new Exception("Unexpected resident API: "+path);
            }
            return new(HttpStatusCode.OK){Content=new StringContent(JsonSerializer.Serialize(body),Encoding.UTF8,"application/json")};
        }
    }
    internal static async Task RunAsync()
    {
        using var handler=new Fixture();
        using var client=new HttpClient(handler,false){BaseAddress=new Uri("http://127.0.0.1:8080/")};
        using(var backend=new ResidentCognitiveBackend(client)){
            var ready=await backend.ProbeAsync(default);
            Check(ready.Model?.Context==16384&&!ready.Waiting,"Recognize actual resident model and slot context.");
            handler.Busy=true;var waiting=await backend.ProbeAsync(default);
            Check(waiting.Model==null&&waiting.Waiting,"Busy endpoint is waiting, not native fallback.");
            handler.Busy=false;handler.WrongModel=true;
            Check((await backend.ProbeAsync(default)) is {Model:null,Waiting:false},"Reject unrelated model.");
            handler.WrongModel=false;
            var tokens=await backend.TemplateAsync("Test",ready.Model!,default);
            handler.Truncate=true;
            bool rejected=false;try{await backend.CompleteAsync(ready.Model!,tokens,default);}catch(InvalidDataException){rejected=true;}
            Check(rejected,"Reject truncated generation.");handler.Truncate=false;
        }
        string dir=Path.Combine(Path.GetTempPath(),"roots-resident-check-"+Guid.NewGuid().ToString("N"));
        try{
            using var timeout=new CancellationTokenSource(TimeSpan.FromSeconds(25));
            await using var mesh=new DesktopMeshService(null!,dir,true,networkProfile:new(IPAddress.Loopback,0,
                p=>new IPEndPoint(IPAddress.Parse(p.Host),p.Port),(remote,local)=>IPAddress.IsLoopback(remote)));
            var mappings=mesh.GetIntelligenceMappings();
            Check(mappings.Resolve(IntelligenceNeeds.Cognitive)?.Backend==IntelligenceModelMapping.Native,"Custom native backend is the default.");
            mappings.Needs[IntelligenceNeeds.Cognitive]="six-stars";
            mappings.Needs[IntelligenceNeeds.ContextRank]="six-stars";
            mesh.SetIntelligenceMappings(mappings);
            mesh.StartResidentCognitive(new ResidentCognitiveBackend(client));
            var created=mesh.CreateCognitive(new(Guid.NewGuid(),"Five words","Select five words about the ocean"));
            async Task<CognitiveView> UntilReady()
            {
                while(true){
                    timeout.Token.ThrowIfCancellationRequested();
                    var view=await mesh.OpenCognitiveAsync(new(created.Info.Address),timeout.Token);
                    Check(view.Summary.Status is not ("Failed" or "Interrupted"),"Resident queue must produce an answer.");
                    if(view.Summary.Status=="Ready")return view;
                    await Task.Delay(100,timeout.Token);
                }
            }
            await UntilReady();
            Check(handler.LastPrompt.Contains("Select five words about the ocean")&&handler.LastPrompt.Contains("Begin working on the objective."),"First task includes the objective.");
            await mesh.InstructCognitiveAsync(new(created.Info.Address,Guid.NewGuid(),"Make them uppercase."),timeout.Token);
            var final=await UntilReady();
            Check(handler.LastPrompt.Contains("Select five words about the ocean")&&handler.LastPrompt.Contains("ocean tide wave coral shell")&&handler.LastPrompt.Contains("Make them uppercase."),"Resident backend receives prior answer and full instruction context.");
            var all=new List<CognitiveEvent>();
            for(int cursor=0;cursor<final.Summary.EventCount;){
                var page=await mesh.OpenCognitiveAsync(new(created.Info.Address,cursor),timeout.Token);
                Check(page.Events.Length>0,"Journal advances.");all.AddRange(page.Events);cursor+=page.Events.Length;
            }
            Check(all.Last(e=>e.Kind=="Output").Text=="OCEAN TIDE WAVE CORAL SHELL","Actual backend answer reaches the Lotus journal.");
            Check(all.Any(e=>e.Kind=="Stage"&&e.Text.Contains("no additional model load")),"Journal distinguishes resident execution.");
        }finally{if(Directory.Exists(dir))Directory.Delete(dir,true);}
        var budget=new AstroRemoteBudget();
        Check(!budget.Policy.Enabled&&budget.TryReserveResident(false)==null,"Resident model does not enable public sharing.");
        using var lease=budget.TryReserveResident(true)??throw new Exception("Owner-paired resident lease unavailable.");
        Check(budget.ResidentCapacity(true).Active==1&&budget.MayContinueResident(true)&&!budget.MayContinueResident(false),"Resident request uses shared revocable operation budget.");
        Console.WriteLine("Resident Six Stars provider, complete context, actual queued journal output and shared admission passed (mock HTTP provider).");
    }
}
