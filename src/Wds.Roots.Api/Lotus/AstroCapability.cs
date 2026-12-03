// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

// Astro decides admission by capability, not by whichever frontend made the
// request. Translation credit applies only to the translation market.
public enum AstroCapability { Translation, Cognitive, NativeWorker }
public sealed record AstroAccessDecision(bool Allowed,string Reason,long? Permit=null);
public static class AstroCapabilityAccess
{
    public static AstroAccessDecision Evaluate(AstroSharePolicy? policy,AstroCapability capability,
        bool bound,long? explicitPermit,bool revoked=false,bool reciprocalEligible=false)
    {
        if(!bound)return new(false,"binding_required");
        if(policy==null)return new(false,"astro_unavailable");
        if(!policy.Enabled)return new(false,"astro_disabled");
        if(revoked)return new(false,"compute_not_granted");
        long? permit=explicitPermit;
        if(capability==AstroCapability.Cognitive&&policy.AllowBoundCognitive)
            permit??=-1; // policy permit, checked again throughout execution
        if(permit==null)return new(false,"compute_not_granted");
        if(capability==AstroCapability.Translation&&policy.ReciprocalOnly&&!reciprocalEligible)
            return new(false,"translation_credit_required");
        return new(true,"",permit);
    }
}
