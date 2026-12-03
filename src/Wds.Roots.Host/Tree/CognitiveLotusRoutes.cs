// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal static class CognitiveLotusRoutes
{
    internal static void Map(RouteGroupBuilder group,Func<DesktopMeshService> mesh)
    {
        var axon=group.MapGroup("/lotus/axon");
        axon.AddEndpointFilter(async (invocation,next)=>{
            if(invocation.HttpContext.Request.Headers.ContainsKey("Origin")||
                invocation.HttpContext.Request.Headers.ContainsKey("Referer"))return Results.StatusCode(403);
            return await next(invocation);
        });
        axon.MapGet("/models",()=>Results.Json(LotusIntelligenceModels.Catalog()));
        axon.MapPost("/intelligence",async (AxonIntelligenceRequest request,HttpContext ctx)=>
            Results.Json(await mesh().GenerateAxonIntelligenceAsync(request,ctx.RequestAborted)));
        axon.MapPost("/knowledge",async (TelephoneKnowledgeRequest request,HttpContext ctx)=>
            Results.Json(await mesh().ResolveAxonKnowledgeAsync(request,ctx.RequestAborted)));
        var routes=group.MapGroup("/lotus/cognitive");
        routes.AddEndpointFilter(async (invocation,next)=>{
            if(invocation.HttpContext.Request.Headers.ContainsKey("Origin")||
                invocation.HttpContext.Request.Headers.ContainsKey("Referer"))return Results.StatusCode(403);
            return await next(invocation);
        });
        routes.MapGet("/status",()=>Results.Json(mesh().CognitiveStatus()));
        routes.MapGet("/list",()=>Results.Json(mesh().ListCognitive()));
        routes.MapPost("/prepare",async (HttpContext ctx)=>
            Results.Json(await mesh().PreparePoeticAsync(new PoeticPrepare(null),ctx.RequestAborted)));
        routes.MapPost("/arm",(CognitiveArm request)=>Results.Json(mesh().ArmCognitive(request)));
        routes.MapPost("/create",(CognitiveCreate request)=>Results.Json(mesh().CreateCognitive(request)));
        routes.MapPost("/open",async (CognitiveOpen request,HttpContext ctx)=>
            Results.Json(await mesh().OpenCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/join",async (CognitiveJoin request,HttpContext ctx)=>
            Results.Json(await mesh().JoinCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/join-decision",async (CognitiveJoinDecision request,HttpContext ctx)=>
            Results.Json(await mesh().DecideCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/instruction",async (CognitiveInstruction request,HttpContext ctx)=>
            Results.Json(await mesh().InstructCognitiveAsync(request,ctx.RequestAborted)));
    }
}
