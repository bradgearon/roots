// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Security;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    const string ExpressionComposeOp="lotus.expression.compose.v1";

    // Local owner requests execute in the host. Remote targets resolve through
    // the identity-bound Axon service, never through an expression-specific socket.
    internal async Task<JsonObject> ComposeExpressionAsync(ExpressionCompose request,CancellationToken ct)
    {
        request.Validate();ct.ThrowIfCancellationRequested();
        if(request.Target==null||request.Target==_identity.Pin)
            return NativeExpressionProvider.Compose(request,ct);
        var message=Message(ExpressionComposeOp);
        message["data"]=JsonSerializer.SerializeToNode(request with{Target=null},WireOptions);
        var connected=await OpenAxonAsync(request.Target,AxonCapability.Expression,message,ct);
        using var session=connected.Item1;
        if(!PrivateAllowed(request.Target)||S(connected.Item2,"op")!=ExpressionComposeOp)
            throw new IOException("Expression Axon route withdrawn.");
        var result=connected.Item2["data"] as JsonObject??throw new IOException("Missing expression response.");
        if(result["resourceVersion"]?.GetValue<string>()!=request.ResourceVersion)
            throw new IOException("Expression resource version mismatch.");
        return (JsonObject)result.DeepClone();
    }

    async Task AcceptExpressionAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,CancellationToken ct)
    {
        JsonObject response;
        try{
            if(!B(request,"session"))throw new UnauthorizedAccessException();
            var input=request["data"]?.Deserialize<ExpressionCompose>(WireOptions)??throw new ArgumentException("Missing expression request.");
            input.Validate();
            if(input.Target!=null)throw new ArgumentException("Expression forwarding forbidden.");
            AstroComputeRuntime runtime;long epoch;
            lock(_gate){
                runtime=compute??throw new UnauthorizedAccessException();
                if(!PrivateAllowed(member)||!computeGrants.TryGetValue(member,out epoch)||
                    !runtime.Access(AstroCapability.NativeWorker,true,epoch,cognitiveRevoked.Contains(member)).Allowed)
                    throw new UnauthorizedAccessException();
            }
            // This CPU-only operation participates in Astro admission without
            // needing a translation model, and is bounded at the native boundary.
            using var lease=runtime.ReserveExpression()??throw new InvalidOperationException("expression_busy");
            if(!ComputeAllowed(member,runtime,epoch)||!runtime.MayContinueExpression())throw new UnauthorizedAccessException();
            ct.ThrowIfCancellationRequested();
            var result=NativeExpressionProvider.Compose(input,ct);
            if(!ComputeAllowed(member,runtime,epoch)||!runtime.MayContinueExpression())throw new UnauthorizedAccessException();
            response=Message(ExpressionComposeOp);response["session"]=true;response["data"]=result;
            if(enroll)response["member_token"]=grant;
        }catch(UnauthorizedAccessException){response=Error("expression_compute_not_granted");}
        catch(Exception e) when(e is ArgumentException or JsonException){response=Error("expression_invalid_request");}
        catch(InvalidOperationException){response=Error("expression_unavailable_or_budget");}
        await WriteAsync(tls,response,ct);
    }
}
