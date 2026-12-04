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

    // Encounter phones use the same transcript-bound owner pairing as
    // cognitive Lotuses. A knowledge-only encounter never grants compute.
    JsonObject AcceptEncounterExpression(string member,string binding,JsonObject request)
    {
        try{
            if(N(request,"version")!=1)return Error("unsupported_version");
            var input=request["data"]?.Deserialize<ExpressionCompose>(WireOptions)??throw new ArgumentException();
            input.Validate();
            if(input.Target!=null)throw new ArgumentException("Expression forwarding forbidden.");
            AstroComputeRuntime runtime;long permit;bool paired;
            lock(_gate){
                if(!EncounterAllowed(member)||cognitiveRevoked.Contains(member)||EncounterLeader is not string leader)
                    throw new UnauthorizedAccessException();
                runtime=compute??throw new UnauthorizedAccessException();
                cognitivePairing?.Enroll(leader,member,binding,ExpressionComposeOp,request["pairing_proofs"]);
                paired=PairedCognitive(member);
                long? explicitGrant=cognitiveEncounterGrants.TryGetValue(member,out var epoch)?epoch:null;
                if(!paired&&!explicitGrant.HasValue)throw new UnauthorizedAccessException();
                // Paired owner requests use the existing cognitive grant;
                // explicit grants retain NativeWorker sharing policy.
                var access=runtime.Access(paired?AstroCapability.Cognitive:AstroCapability.NativeWorker,true,explicitGrant,paired:paired);
                if(!access.Allowed||access.Permit is not long value)throw new UnauthorizedAccessException();
                permit=value;
            }
            bool Allowed(){
                lock(_gate){
                    if(!EncounterAllowed(member)||cognitiveRevoked.Contains(member)||!ReferenceEquals(compute,runtime)||runtime.Stopping.IsCancellationRequested)return false;
                    if(paired)return PairedCognitive(member);
                    return cognitiveEncounterGrants.TryGetValue(member,out var epoch)&&epoch==permit&&
                        runtime.Access(AstroCapability.NativeWorker,true,epoch).Allowed;
                }
            }
            using var lease=runtime.ReserveExpression(paired)??throw new InvalidOperationException("expression_busy");
            if(!Allowed()||!runtime.MayContinueExpression(paired))throw new UnauthorizedAccessException();
            var result=NativeExpressionProvider.Compose(input,_lifetime.Token);
            if(!Allowed()||!runtime.MayContinueExpression(paired))throw new UnauthorizedAccessException();
            var response=Message(ExpressionComposeOp);response["session"]=true;response["data"]=result;return response;
        }catch(UnauthorizedAccessException){return Error("expression_compute_not_granted");}
        catch(ExpressionWordException e){return Error(e.Code);}
        catch(Exception e) when(e is ArgumentException or JsonException){return Error("expression_invalid_request");}
        catch(InvalidOperationException){return Error("expression_unavailable_or_budget");}
        catch(OperationCanceledException){return Error("expression_unavailable_or_budget");}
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
        catch(ExpressionWordException e){response=Error(e.Code);}
        catch(Exception e) when(e is ArgumentException or JsonException){response=Error("expression_invalid_request");}
        catch(InvalidOperationException){response=Error("expression_unavailable_or_budget");}
        await WriteAsync(tls,response,ct);
    }
}
