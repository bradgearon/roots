// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    readonly object residencyGate=new();
    AstroBrainResidency? brainResidency;
    AstroDesktopPressure? brainPressure;
    internal AstroBrainResidency BrainResidency
    {
        get{lock(residencyGate)return brainResidency??=new(Path.Combine(_directory,"astro-residency.json"),_lifetime.Token);}
    }
    internal AstroBrainDecision BrainHeartbeat(AstroBrainReport report)
    {
        if(!OperatingSystem.IsWindows())throw new ArgumentException("Desktop brain control requires Windows.");
        lock(residencyGate){
            var manager=BrainResidency;
            brainPressure??=new(Path.Combine(_directory,"astro-gpu-applications.json"));
            var sample=brainPressure.Sample(manager.Settings,Volatile.Read(ref astro)?.Hardware,report.Pid);
            return manager.Exchange(report,sample);
        }
    }
    void DisposeBrainResidency()
    {
        lock(residencyGate){brainResidency?.Dispose();brainPressure?.Dispose();}
    }
}
