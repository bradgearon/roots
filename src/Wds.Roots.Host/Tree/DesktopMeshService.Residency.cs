// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using Wds.Roots.Api.Lotus;
using Wds.Roots.Client;

namespace Wds.Roots.Host;

internal sealed partial class DesktopMeshService
{
    readonly object residencyGate=new();
    AstroBrainResidency? brainResidency;
    AstroDesktopPressure? brainPressure;
    AstroBrainEventServer? brainEvents;
    internal AstroBrainResidency BrainResidency
    {
        get{lock(residencyGate)return brainResidency??=new(Path.Combine(_directory,"astro-residency.json"),_lifetime.Token);}
    }
    internal void StartBrainEvents(AstroLocalMonitor monitor)
    {
        if(!OperatingSystem.IsWindows())return;
        lock(residencyGate){
            if(brainEvents!=null)return;
            var manager=BrainResidency;
            var pressure=brainPressure=new(Path.Combine(_directory,"astro-gpu-applications.json"));
            brainEvents=new(BrainPipeWire.Name(LotusNodeInstance.AdminPort),manager,
                report=>pressure.Sample(manager.Settings,monitor.Hardware,report.Pid),
                _lifetime.Token,monitor);
        }
    }
    async Task DisposeBrainResidencyAsync()
    {
        AstroBrainEventServer? events;
        lock(residencyGate){events=brainEvents;brainEvents=null;}
        if(events!=null)await events.DisposeAsync();
        lock(residencyGate){brainResidency?.Dispose();brainPressure?.Dispose();}
    }
}
