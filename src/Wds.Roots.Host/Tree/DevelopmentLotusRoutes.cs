// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal static class DevelopmentLotusRoutes
{
    internal static void Map(RouteGroupBuilder group,Func<DesktopMeshService> mesh)
    {
        // Inherit DesktopRootsHost's loopback + owner token authorization.
        // Browser origins and referers are explicitly blocked, as for native
        // cognitive control. Never register these routes on the LAN bridge.
        var routes=group.MapGroup("/lotus/development");
        routes.AddEndpointFilter(async (invocation,next)=>{
            if(invocation.HttpContext.Request.Headers.ContainsKey("Origin")||
                invocation.HttpContext.Request.Headers.ContainsKey("Referer"))return Results.StatusCode(403);
            return await next(invocation);
        });
        routes.MapGet("/grants",()=>Results.Json(mesh().ListDevelopmentGrants()));
        routes.MapPost("/grants",(DevelopmentWorkspaceGrant grant)=>Results.Json(mesh().SaveDevelopmentGrant(grant)));
        routes.MapPost("/grants/remove",(DevelopmentGrantRemove input)=>{mesh().RemoveDevelopmentGrant(input.Id);return Results.Json(new{ok=true});});
        routes.MapGet("/catalog",()=>Results.Json(mesh().DevelopmentCatalog()));
        routes.MapPost("/jobs",(DevelopmentGrantStart input)=>Results.Json(mesh().StartDevelopmentGrant(input)));
        routes.MapGet("/jobs/{run:guid}",(Guid run)=>Results.Json(mesh().DevelopmentJobStatus(run)));
        routes.MapGet("/jobs/{run:guid}/conversation",(Guid run)=>Results.Json(mesh().DevelopmentConversationHistory(run)));
        routes.MapPost("/jobs/{run:guid}/resume",(Guid run)=>Results.Json(mesh().ResumeDevelopmentGrant(run)));
        routes.MapPost("/jobs/{run:guid}/cancel",(Guid run)=>Results.Json(mesh().CancelDevelopmentGrant(run)));
        routes.MapPost("/run",async (DevelopmentRequest request,HttpContext ctx)=>
            Results.Json(await mesh().RunDevelopmentAsync(request,ctx.RequestAborted)));
        routes.MapPost("/{run:guid}/resume",async (Guid run,HttpContext ctx)=>
            Results.Json(await mesh().ResumeDevelopmentAsync(run,ctx.RequestAborted)));
        routes.MapGet("/{run:guid}/apply-preview",(Guid run)=>Results.Json(mesh().PreviewDevelopmentApply(run)));
        routes.MapGet("/{run:guid}/apply-status",(Guid run)=>Results.Json(mesh().DevelopmentApplyStatus(run)));
        routes.MapPost("/{run:guid}/apply",(Guid run,DevelopmentApplyRequest approval,HttpContext ctx)=>{
            if(run!=approval.Run)return Results.BadRequest(new{ok=false,error="run_mismatch"});
            return Results.Json(mesh().ApplyDevelopment(approval,ctx.RequestAborted));
        });
        routes.MapGet("/{run:guid}",(Guid run)=>Results.Json(mesh().DevelopmentStatus(run)));
        routes.MapGet("/{run:guid}/desktop",(Guid run,HttpContext ctx)=>{
            var state=mesh().DevelopmentStatus(run);
            var snapshot=new DevelopmentDesktopSnapshot(state.Run,state.Status,state.Operations,state.Outcomes,state.Changes,state.Events);
            byte[] payload=System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(snapshot,new System.Text.Json.JsonSerializerOptions(System.Text.Json.JsonSerializerDefaults.Web));
            string tag="\""+Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(payload))+"\"";
            ctx.Response.Headers["ETag"]=tag;
            if(ctx.Request.Headers["If-None-Match"].ToString().Split(',').Any(value=>value.Trim()==tag))
                return Results.StatusCode(304);
            return Results.Bytes(payload,"application/json");
        });
        routes.MapGet("/{run:guid}/diagnostics",(Guid run)=>Results.Json(mesh().DevelopmentDiagnosticReport(run)));
        routes.MapGet("/{run:guid}/workspace",(Guid run)=>
            Results.Json(new {path=mesh().DevelopmentWorkspacePath(run)}));
    }
}
