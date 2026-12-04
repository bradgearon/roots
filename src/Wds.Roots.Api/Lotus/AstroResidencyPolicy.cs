// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
namespace Wds.Roots.Api.Lotus;

public sealed record AstroResidencySettings(int IdleSeconds=120,int FreeVramMiB=1500,
    int RecoverySeconds=15,bool Prefetch=true,bool FullscreenPriority=true,bool LearnApplications=true,
    bool Enabled=true)
{
    public void Validate()
    {
        if(IdleSeconds is <15 or >3600||FreeVramMiB is <256 or >16384||RecoverySeconds is <0 or >120)
            throw new ArgumentException("Invalid Astro residency policy.");
    }
}
public sealed record AstroBrainReport(Guid Session,string State,int ModelMiB,int Pid=0,long Activation=0);
public sealed record AstroBrainDecision(string Action,string Reason,bool Prefetch);
public sealed record AstroResidencyStatus(bool Managed,string State,string Desired,string Reason,int Active,
    long? FreeMiB,int ModelMiB,AstroResidencySettings Settings,int LearnedApplications);
