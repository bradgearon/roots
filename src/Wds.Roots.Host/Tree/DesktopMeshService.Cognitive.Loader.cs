// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Net.Security;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// Native state preparation is a scoped intelligence need, not a request to
// launch an arbitrary program. The receiving node resolves its own mapping.
internal sealed partial class DesktopMeshService
{
    Task? mappedWorkerPreparation;
    PoeticProvider? failedWorkerSettings;
    DateTimeOffset failedWorkerUntil;

    bool PreparedFor(PoeticProvider settings)
    {
        lock(_gate)return poeticProvider?.Settings==settings;
    }

    bool CognitiveWorkerAllowed(string peer)
    {
        lock(_gate){
            if(!PrivateAllowed(peer)||compute?.Budget.Policy is not {Enabled:true}||cognitiveRevoked.Contains(peer))return false;
            return cognitiveArmedOwner==peer&&cognitiveArmUntil>DateTimeOffset.UtcNow||
                computeGrants.ContainsKey(peer);
        }
    }

    internal async Task<object> PrepareMappedCognitiveAsync(CancellationToken ct)
    {
        PoeticProvider settings;
        lock(_gate)settings=ResolveCognitiveProvider().Settings??throw new InvalidOperationException("No mapped native cognitive model.");
        return PreparedFor(settings)?PoeticStatus():await PreparePoeticAsync(new PoeticPrepare(null),ct,settings);
    }

    async Task PrepareMappedWorkerAsync(PoeticProvider settings)
    {
        try{
            await PreparePoeticAsync(new PoeticPrepare(null),_lifetime.Token,settings);
            lock(_gate){failedWorkerSettings=null;failedWorkerUntil=default;}
        }catch(Exception e) when(e is not OutOfMemoryException){
            lock(_gate){failedWorkerSettings=settings;failedWorkerUntil=DateTimeOffset.UtcNow.AddSeconds(30);}
            Console.Error.WriteLine("Mapped native worker preparation: "+e.GetType().Name);
        }
    }

    JsonObject WorkerPreparationResponse(string member,string grant,bool enroll,JsonObject request)
    {
        lock(_gate){
            if(!B(request,"session")||!PoeticCache.IsDigest(S(request,"profile"))||!CognitiveWorkerAllowed(member))
                return Error("lotus_worker_not_authorized");
            var response=Message(CognitiveWorkerPrepareOp);response["session"]=true;
            if(enroll)response["member_token"]=grant;
            var selection=ResolveCognitiveProvider(IntelligenceNeeds.NativeState);
            if(selection.Settings is not {} settings){response["status"]=selection.Block??"lotus_experimental_provider_invalid";return response;}
            if(residentCognitiveRunning||poeticActive!=null||poeticPreparing){response["status"]="busy";return response;}
            if(settings.StateProfile==null){response["status"]="state_profile_required";return response;}
            if(PreparedFor(settings)){
                if(!poeticProvider!.CanShare){response["status"]="state_profile_unsupported";return response;}
                if(poeticProvider!.Profile!=S(request,"profile")){response["status"]="profile_mismatch";return response;}
                var capacity=compute?.NativeCapacity(settings.GpuLayers!=0,poeticProvider.ModelBytes);
                response["status"]=capacity?.Available>0?"ready":"busy";
                response["profile"]=poeticProvider.Profile;
                return response;
            }
            if(failedWorkerSettings==settings&&failedWorkerUntil>DateTimeOffset.UtcNow){
                response["status"]="preparation_failed";return response;
            }
            if(mappedWorkerPreparation==null||mappedWorkerPreparation.IsCompleted)
                mappedWorkerPreparation=PrepareMappedWorkerAsync(settings);
            response["status"]="preparing";return response;
        }
    }

    async Task AcceptCognitiveWorkerPrepareAsync(SslStream tls,string member,string grant,bool enroll,JsonObject request,CancellationToken ct)
    {
        var reply=WorkerPreparationResponse(member,grant,enroll,request);
        await WriteAsync(tls,reply,ct);
    }

    async Task CheckMappedWorkerAsync(string peer,string profile,CancellationToken ct)
    {
        var request=Message(CognitiveWorkerPrepareOp);request["profile"]=profile;
        var connection=await OpenAxonAsync(peer,AxonCapability.NativeState,request,ct);
        using var session=connection.Item1;
        var reply=connection.Item2;
        if(S(reply,"op")!=CognitiveWorkerPrepareOp)throw new IOException("Unexpected mapped worker preparation response.");
        switch(S(reply,"status")){
            case "ready":
                if(S(reply,"profile")!=profile)throw new IOException("Mapped native state profile mismatch.");
                return;
            case "busy":case "preparing":
                throw new CognitiveCapacityChanged("The selected worker is preparing its mapped native model or waiting for capacity.");
            case "profile_mismatch":
                throw new InvalidOperationException("The selected worker's declared native state profile and cache settings must match.");
            case "state_profile_required":case "state_profile_unsupported":
                throw new InvalidOperationException("Configure a matching shared stateProfile and supported cache adapter on the worker.");
            default:
                throw new InvalidOperationException("Selected worker cannot prepare its mapped native intelligence: "+S(reply,"status"));
        }
    }

    async Task DrainMappedWorkerPreparationAsync()
    {
        Task? task;lock(_gate)task=mappedWorkerPreparation;
        if(task!=null)await task;
    }
}
