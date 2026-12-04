using Wds.Roots.Api.Lotus;
using Wds.Roots.Host;

internal static class AstroResidencyChecks
{
    static void Check(bool ok,string message){if(!ok)throw new Exception(message);}
    internal static async Task RunAsync()
    {
        long tick=100000;
        string dir=Path.Combine(Path.GetTempPath(),"roots-residency-"+Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try{
            using var manager=new AstroBrainResidency(Path.Combine(dir,"policy.json"),CancellationToken.None,()=>tick);
            var session=Guid.NewGuid();
            AstroPressureReading clear=new(12000,24000,false,false,0);
            AstroBrainDecision Report(string state,long activation=0,AstroPressureReading? sample=null)=>
                manager.Exchange(new(session,state,5000,0,activation),sample??clear);
            Check(await manager.AcquireAsync(true,CancellationToken.None)==null,"Unenrolled installations retain compatibility.");
            Check(Report("unloaded").Action=="unload","Background startup does not load Gemma.");
            Check(Report("unloaded",1).Action=="load","Opening Six Stars requests a load.");
            Check(Report("loading",1).Action=="load","No repeated load transition while warming.");
            Check(Report("ready",1,clear with{FreeMiB=7000}).Action=="load","Ready after model initialization.");
            Check(manager.NextDeadlineMilliseconds()==120000,"Only a one-shot idle deadline is needed.");
            var lease=await manager.AcquireAsync(false,CancellationToken.None)??throw new Exception("Missing brain lease.");
            Check(manager.NextDeadlineMilliseconds()==null,"Active lease removes the idle deadline.");
            tick+=120001;
            Check(Report("ready",1,clear with{FreeMiB=7000}).Action=="load","Active inference defeats idle timeout.");
            var game=clear with{Fullscreen=true,FreeMiB=4000};
            Check(Report("ready",1,game).Action=="hold"&&!manager.Ready,"Stop admission before draining.");
            Check(lease.Token.IsCancellationRequested,"Game pressure cancels active inference.");
            Check(manager.NextDeadlineMilliseconds()==2000,"Pressure creates one drain deadline.");
            lease.Dispose();
            Check(Report("ready",1,game).Action=="unload","Release model when drained.");
            Check(Report("unloaded",1,game with{Fullscreen=false,LearnedRunning=true}).Action=="unload","Known running game blocks even without foreground.");
            Check(Report("unloaded",1).Reason=="recovery_delay","Wait for stable recovery.");
            Check(manager.NextDeadlineMilliseconds()==15000,"Recovery schedules a single deadline.");
            tick+=14999;Check(Report("unloaded",1).Action=="unload","No premature recovery.");
            tick+=1;Check(Report("unloaded",1).Action=="load","Recover prior resident model.");
            Check(Report("ready",1,clear with{FreeMiB=7000}).Action=="load","Recovered model ready.");
            tick+=120001;Check(Report("ready",1,clear with{FreeMiB=7000}).Action=="unload","Idle eviction.");
            Check(Report("unloaded",1).Action=="unload","Idle eviction stays asleep.");
            try{using var ignored=await manager.AcquireAsync(false,CancellationToken.None);throw new Exception("Background request woke brain.");}
            catch(AstroResidencyBlocked){}
            Check(Report("unloaded",2,clear with{FreeMiB=5500}).Reason=="insufficient_reload_headroom","Reject cold allocation without headroom.");
            Check(Report("unloaded",2).Action=="load","Warm when headroom permits.");
            Check(Report("ready",2,clear with{FreeMiB=7000}).Action=="load","Brain ready.");
            tick+=60000; // No periodic controller reports at all.
            using(var longLived=await manager.AcquireAsync(false,CancellationToken.None)??throw new Exception("Live pipe treated as stale.")){
                manager.Disconnect(session);
                Check(longLived.Token.IsCancellationRequested,"Disconnection cancels the live lease.");
            }
            try{using var ignored=await manager.AcquireAsync(true,CancellationToken.None);throw new Exception("Disconnected controller accepted work.");}
            catch(AstroResidencyBlocked){} 
            Check(Report("unloaded",3).Action=="load","Reconnect without a heartbeat.");
            Check(Report("ready",3,clear with{FreeMiB=7000}).Action=="load","Brain is resident before native switch.");
            var activeLease=await manager.AcquireAsync(false,CancellationToken.None)??throw new Exception("Missing resident lease.");
            var switching=manager.AcquireNativeSwitchAsync(CancellationToken.None);
            Check(!switching.IsCompleted&&!manager.Ready&&manager.NativeSwitchRequested,"Switch inhibits new admission.");
            Check(Report("ready",3).Action=="hold"&&!activeLease.Token.IsCancellationRequested,"Switch drains without cancelling active requests.");
            try{using var ignored=await manager.AcquireAsync(true,CancellationToken.None);throw new Exception("Switch admitted another request.");}
            catch(AstroResidencyBlocked e){Check(e.Message=="native_model_switch","Explicit switch reason.");}
            activeLease.Dispose();
            Check(Report("ready",3).Action=="unload","Unload after the last resident lease.");
            Check(!switching.IsCompleted,"No admission until controller confirms unload.");
            Check(Report("unloaded",3).Action=="unload","Controller confirmed unload.");
            using(var native=await switching??throw new Exception("Missing switch lease.")){
                manager.Warm();manager.HintPending();
                Check(Report("unloaded",4).Action=="unload"&&!manager.Ready,"No reload between native stages.");
            }
            Check(!manager.NativeSwitchRequested&&Report("unloaded",4).Action=="load","New explicit demand can resume after switch.");
            Check(Report("ready",4).Action=="load","Brain ready again.");
            using(var cancel=new CancellationTokenSource()){
                var pending=manager.AcquireNativeSwitchAsync(cancel.Token);
                cancel.Cancel();
                try{using var ignored=await pending;throw new Exception("Cancelled switch succeeded.");}
                catch(OperationCanceledException){}
                Check(!manager.NativeSwitchRequested,"Cancelled switch released inhibitor.");
            }
            manager.SetPolicy(new AstroResidencySettings(IdleSeconds:90));
            using var restored=new AstroBrainResidency(Path.Combine(dir,"policy.json"),CancellationToken.None);
            Check(restored.Settings.IdleSeconds==90,"Persist Astro policy.");
            Console.WriteLine("Astro residency state checks passed.");
        }finally{Directory.Delete(dir,true);}
    }
}
