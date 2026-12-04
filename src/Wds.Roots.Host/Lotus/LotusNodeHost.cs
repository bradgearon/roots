// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net;
using System.Security.Cryptography;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;
using Wds.Roots.Host.Runtime;

namespace Wds.Roots.Host;

// A real second Roots identity, not another UI or a second translation stack.
// Mesh, Tree, provider configuration, native processes and admin token all
// belong to this instance. Translation/browser/surface listeners are absent.
internal static class LotusNodeHost
{
    sealed class NoTranslation:ITranslationService
    {
        public Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken ct)=>
            Task.FromException<TranslationResponse>(new InvalidOperationException("This node hosts cognitive Lotuses, not translation."));
    }
    sealed record Enable(bool Enabled);
    sealed record Binding(string Invitation);
    sealed record Grant(string Pin,bool Enabled);

    internal static async Task<int> RunAsync(string[] args)
    {
        var index=Array.IndexOf(args,"--lotus-node");
        if(index<0||index+1>=args.Length||!int.TryParse(args[index+1],out int slot)||slot is <2 or >9){
            Console.Error.WriteLine("Usage: --lotus-node 2–9");return 2;
        }
        LotusNodeInstance.Select(slot);
        string root=LotusNodeInstance.Root;
        int meshPort=LotusNodeInstance.MeshPort,adminPort=LotusNodeInstance.AdminPort,inferencePort=LotusNodeInstance.InferencePort;
        try{
            using var lease=HostInstanceLease.Acquire(Path.Combine(root,"desktop-host.lock"),"Lotus node "+slot,
                $"{meshPort}, {adminPort} and {inferencePort}");
            RuntimePort.EnsureAvailable(meshPort,allAddresses:true);
            RuntimePort.EnsureAvailable(adminPort,includeIPv6:true);
            RuntimePort.EnsureAvailable(inferencePort);
            using var stop=new CancellationTokenSource();
            using var shutdown=new ConsoleShutdown(stop,"Lotus node "+slot,TimeSpan.FromSeconds(22));
            PoeticProvider.EnsurePrivate(root);
            string secret;
            if(File.Exists(LotusNodeInstance.TokenPath)){
                secret=File.ReadAllText(LotusNodeInstance.TokenPath).Trim();
                if(!PoeticCache.IsDigest(secret)||secret==PoeticCache.EmptyDigest)throw new InvalidDataException("Invalid node admin token.");
            }else{
                secret=Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant();
                using var stream=new FileStream(LotusNodeInstance.TokenPath,FileMode.CreateNew,FileAccess.Write,FileShare.None);
                using var writer=new StreamWriter(stream);writer.Write(secret);
            }
            await using var host=DesktopRootsHost.TryOpen(Directory.GetCurrentDirectory(),true,root,meshPort,privateOnly:true)
                ??throw new InvalidOperationException("Build the native desktop Tree library first.");
            var mesh=host.Mesh();
            // The unverified translation profile cannot advertise or grant
            // translation capacity; the same hardware monitor/admission
            // policy still protects native cognitive inference.
            await using var monitor=new AstroLocalMonitor(new("lotus-native",null,"cuda","native-slot",null,null,false),Path.Combine(root,"Astro"));
            var local=new LocalTranslationLotus(new NoTranslation(),4,monitor.Index);
            var runtime=new AstroComputeRuntime(local,monitor,stop.Token);
            host.AttachAstro(monitor,runtime);
            mesh.Enable(true);
            if(mesh.ListenerPort!=meshPort)throw new IOException("Private Mesh listener failed.");
            var builder=WebApplication.CreateBuilder(new WebApplicationOptions{Args=[]});
            builder.Logging.SetMinimumLevel(LogLevel.Warning);
            builder.WebHost.ConfigureKestrel(o=>{o.ListenLocalhost(adminPort);o.Limits.MaxRequestBodySize=32*1024;o.AddServerHeader=false;});
            await using var app=builder.Build();
            var routes=app.MapGroup("/api/tree/v1");
            routes.AddEndpointFilter(async (invocation,next)=>{
                var ctx=invocation.HttpContext;ctx.Response.Headers.CacheControl="no-store";
                if(ctx.Connection.LocalPort!=adminPort||ctx.Connection.RemoteIpAddress==null||
                    !IPAddress.IsLoopback(ctx.Connection.RemoteIpAddress)||
                    ctx.Request.Headers.ContainsKey("Origin")||ctx.Request.Headers.ContainsKey("Referer")||
                    !LocalTranslationGateway.IsAuthorized(ctx.Request.Headers["X-SixStars-Token"].ToString(),secret))
                    return Results.Unauthorized();
                try{return await next(invocation);}
                catch(OperationCanceledException){return Results.StatusCode(499);}
                catch(ArgumentException){return Results.BadRequest(new{ok=false,error="invalid_request"});}
                catch(Exception e){return Results.Json(new{ok=false,error="node_operation_failed",detail=e.GetType().Name},statusCode:503);}
            });
            routes.MapGet("/mesh/invitations",()=>Results.Json(new{ok=true,items=mesh.Invitations()}));
            routes.MapPost("/mesh/bind",(Binding b)=>{mesh.Bind(b.Invitation);return Results.Json(new{ok=true,mesh=mesh.Status()});});
            routes.MapPost("/mesh/listen",(Enable e)=>{mesh.Enable(e.Enabled);return Results.Json(new{ok=true,mesh=mesh.Status()});});
            routes.MapGet("/mesh/compute",()=>Results.Json(mesh.ComputeStatus()));
            routes.MapPost("/mesh/compute/policy",(AstroSharePolicy policy)=>{mesh.SetComputePolicy(policy);return Results.Json(new{ok=true});});
            routes.MapPost("/mesh/compute/grant",(Grant g)=>{mesh.SetComputeGrant(g.Pin,g.Enabled);return Results.Json(new{ok=true});});
            CognitiveLotusRoutes.Map(routes,()=>mesh);
            DevelopmentLotusRoutes.Map(routes,()=>mesh);
            routes.MapGet("/lotus/poetic/status",()=>Results.Json(mesh.PoeticStatus()));
            routes.MapPost("/lotus/poetic/prepare",async(PoeticPrepare p,HttpContext ctx)=>Results.Json(await mesh.PreparePoeticAsync(p,ctx.RequestAborted)));
            routes.MapPost("/lotus/poetic/stop",()=>Results.Json(mesh.StopPoetic()));
            // Same bounded streamed events as the normal local host.
            routes.MapPost("/lotus/poetic/run",async(PoeticRunRequest request,HttpContext ctx)=>{
                ctx.Response.ContentType="application/x-ndjson";
                var json=new System.Text.Json.JsonSerializerOptions(System.Text.Json.JsonSerializerDefaults.Web);
                await mesh.RunPoeticAsync(request,async e=>{
                    await ctx.Response.WriteAsync(System.Text.Json.JsonSerializer.Serialize(e,json)+"\n",ctx.RequestAborted);
                    await ctx.Response.Body.FlushAsync(ctx.RequestAborted);
                },ctx.RequestAborted);
            });
            await app.StartAsync(stop.Token);
            var status=mesh.CognitiveStatus();
            Console.WriteLine($"Roots node {slot} · root://id/{status.LocalPin}");
            Console.WriteLine($"Mesh TCP {meshPort} · local admin {adminPort} · native inference {inferencePort}");
            Console.WriteLine("Independent node data: "+root);
            Console.WriteLine("Use the Lotus window's Mesh setup to copy this node's private invitation, bind peers and grant compute.");
            try{await Task.Delay(Timeout.Infinite,stop.Token);}
            catch(OperationCanceledException) when(stop.IsCancellationRequested){}
            await app.StopAsync(CancellationToken.None);return 0;
        }catch(Exception e){
            Console.Error.WriteLine("Lotus node failed: "+e.Message);return 1;
        }
    }
}
