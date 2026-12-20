// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal static class CognitiveLotusRoutes
{
    sealed record BoundPolicy(bool Enabled);
    internal static void Map(RouteGroupBuilder group,Func<DesktopMeshService> mesh)
    {
        var axons=group.MapGroup("/lotus/axon");
        axons.AddEndpointFilter(async (invocation,next)=>{
            if(invocation.HttpContext.Request.Headers.ContainsKey("Origin")||
                invocation.HttpContext.Request.Headers.ContainsKey("Referer"))return Results.StatusCode(403);
            return await next(invocation);
        });
        axons.MapPost("/chat",async (HttpContext ctx)=>await mesh().ResolveChatAxonAsync(ctx));
        axons.MapPost("/vision",async (HttpContext ctx)=>await mesh().ResolveChatAxonAsync(ctx,true));
        axons.MapPost("/speech/transcribe",async (HttpContext ctx)=>await mesh().ResolveSpeechAxonAsync(ctx,SpeechAxonOperation.Transcribe));
        axons.MapGet("/speech/tts/health",async (HttpContext ctx)=>await mesh().ResolveSpeechAxonAsync(ctx,SpeechAxonOperation.Health));
        axons.MapPost("/speech/tts/v1/audio/voices",async (HttpContext ctx)=>await mesh().ResolveSpeechAxonAsync(ctx,SpeechAxonOperation.RegisterVoice));
        axons.MapPost("/speech/tts/v1/audio/speech",async (HttpContext ctx)=>await mesh().ResolveSpeechAxonAsync(ctx,SpeechAxonOperation.Synthesize));
        var routes=group.MapGroup("/lotus/cognitive");
        routes.AddEndpointFilter(async (invocation,next)=>{
            if(invocation.HttpContext.Request.Headers.ContainsKey("Origin")||
                invocation.HttpContext.Request.Headers.ContainsKey("Referer"))return Results.StatusCode(403);
            return await next(invocation);
        });
        routes.MapPost("/rooms/register",(LiveRoomRegistration request)=>Results.Json(mesh().RegisterLiveRoom(request)));
        routes.MapGet("/status",()=>Results.Json(mesh().CognitiveStatus()));
        routes.MapGet("/intelligence-mappings",()=>Results.Json(mesh().GetIntelligenceMappings()));
        routes.MapPost("/intelligence-mappings",(IntelligenceMappings mappings)=>Results.Json(mesh().SetIntelligenceMappings(mappings)));
        routes.MapGet("/list",()=>Results.Json(mesh().ListCognitive()));
        routes.MapPost("/bound-compute",(BoundPolicy request)=>Results.Json(mesh().SetBoundCognitive(request.Enabled)));
        routes.MapPost("/prepare",async (HttpContext ctx)=>
            Results.Json(await mesh().PrepareMappedCognitiveAsync(ctx.RequestAborted)));
        routes.MapPost("/arm",(CognitiveArm request)=>Results.Json(mesh().ArmCognitive(request)));
        routes.MapPost("/create",(CognitiveCreate request)=>Results.Json(mesh().CreateCognitive(request)));
        routes.MapPost("/open",async (CognitiveOpen request,HttpContext ctx)=>
            Results.Json(await mesh().OpenCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/join",async (CognitiveJoin request,HttpContext ctx)=>
            Results.Json(await mesh().JoinCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/join-decision",async (CognitiveJoinDecision request,HttpContext ctx)=>
            Results.Json(await mesh().DecideCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/expression",async (ExpressionCompose request,HttpContext ctx)=>
            Results.Json(await mesh().ComposeExpressionAsync(request,ctx.RequestAborted)));
        routes.MapPost("/instruction",async (CognitiveInstruction request,HttpContext ctx)=>
            Results.Json(await mesh().InstructCognitiveAsync(request,ctx.RequestAborted)));
        routes.MapPost("/live-knowledge",async (LiveCognitiveKnowledge request,HttpContext ctx)=>
            await mesh().RelayCognitiveKnowledgeAsync(request,ctx));
    }
}
