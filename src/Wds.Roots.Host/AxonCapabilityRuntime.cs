// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Wds.Roots.Api.LanguageDetection;
using Wds.Roots.Api.Translation;

namespace Wds.Roots.Host;

// One capability registry behind the authenticated paired-compute Axon.
// Translation uses the real persistent Lotus/ Astro views, not a new
// scheduler or a parallel model server. Providers are private executors.
internal sealed class AxonCapabilityRuntime(
    ITranslationService browser,ITranslationService android,ITranslationService live,
    ILanguageDetectionService detector,IntelligenceBackend? intelligence=null,
    Func<HttpContext,bool>? pairedDevice=null,string? ownerPin=null,
    Wds.Roots.Api.Lotus.LocalTranslationLotus? admission=null)
{
    internal const string SocketPath="/api/axon/v1/socket";
    internal const string Translate="language.translate",Detect="language.detect",
        Generate="intelligence.generate",Health="intelligence.health";
    static readonly JsonSerializerOptions Json=new(JsonSerializerDefaults.Web);
    internal ITranslationService Translation(TranslationFrontend frontend)=>frontend switch{
        TranslationFrontend.Live=>live,TranslationFrontend.Android=>android,_=>browser
    };
    internal ILanguageDetectionService Detector=>detector;
    // This owner is explicitly the compute TLS certificate namespace,
    // not an asserted equivalence with the REP or private Mesh certificate.
    internal string? Address(HttpContext context,bool mobile)
    {
        if(ownerPin==null)return null;
        string device=mobile?context.Request.Headers["X-Roots-Translation-Device"].ToString():"browser";
        if(mobile&&!Runtime.TranslationDeviceBinding.Valid(device))return null;
        string scope=Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes("roots.paired.compute.axon.v1\0"+ownerPin+"\0"+device))).ToLowerInvariant();
        return "root://id/"+ownerPin+"/axon/"+scope;
    }
    internal bool CanGenerate(HttpContext context,bool mobile)=>mobile&&intelligence!=null&&pairedDevice?.Invoke(context)==true;
    internal string[] Capabilities(HttpContext context,bool mobile)=>
        mobile&&intelligence!=null&&pairedDevice?.Invoke(context)==true?[Translate,Detect,Generate,Health]:[Translate,Detect];
    internal async Task<object> InvokeAsync(string operation,JsonElement input,TranslationFrontend frontend,
        Func<bool> authorizedIntelligence,CancellationToken ct)
    {
        if(operation is Translate or Detect){
            var request=input.Deserialize<TranslationRequest>(Json);
            if(request==null||string.IsNullOrWhiteSpace(request.Text)||request.Text.Length>12000)
                throw new ArgumentException("Invalid translation input.");
            if(operation==Detect){
                var d=await detector.DetectAsync(request.Text,ct);
                return new {operation="detect",language=d.Language,confidence=d.Confidence,reliable=d.Reliable,model=d.Model,elapsedMs=d.ElapsedMs};
            }
            var t=await Translation(frontend).TranslateAsync(request,ct);
            return new {translation=t.Translation,sourceLang=t.SourceLang,targetLang=t.TargetLang,model=t.Model,elapsedMs=t.ElapsedMs};
        }
        if(operation is Generate or Health){
            // General intelligence retains its own local capability enablement
            // and a registered paired-device requirement, never public discovery
            // or a browser token alone. Future permission policy plugs in here.
            if(!authorizedIntelligence())throw new IntelligenceFailure(403,"capability_denied");
            if(intelligence==null)throw new IntelligenceFailure(503,"intelligence_unavailable");
            if(operation==Health){
                if(!await intelligence.ReadyAsync(ct))throw new IntelligenceFailure(503,"intelligence_unavailable");
                return new {version=IntelligenceProtocol.Version,ok=true,capability="intelligence",model=IntelligenceProtocol.Model,modelSha=IntelligenceProtocol.ModelSha};
            }
            var request=input.Deserialize<IntelligenceRequest>(Json);
            IntelligenceProtocol.Validate(request);
            var result=admission==null
                ?await intelligence.GenerateAsync(request!,ct)
                :await admission.ExecuteStandardAsync(token=>intelligence.GenerateAsync(request!,token),ct);
            if(!authorizedIntelligence())throw new IntelligenceFailure(403,"capability_denied");
            return result;
        }
        throw new IntelligenceFailure(400,"unsupported_capability");
    }
}
