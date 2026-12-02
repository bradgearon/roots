// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

// Outbound disclosure is separate from permission to serve others.
// The selection is intentionally session-local and starts disabled.
internal enum TranslationFrontend { Live, Browser, Android }
internal sealed record LiveLotusPolicy(bool Enabled=false,string[]? Peers=null,int RemoteBudgetMs=5000,bool PreferRemote=false,
    bool BrowserEnabled=false,bool AndroidEnabled=false)
{
    internal bool AnyRemote=>Enabled||BrowserEnabled||AndroidEnabled;
    internal bool Permits(TranslationFrontend frontend)=>frontend switch{
        TranslationFrontend.Live=>Enabled,TranslationFrontend.Browser=>BrowserEnabled,
        TranslationFrontend.Android=>AndroidEnabled,_=>false};
}

internal sealed partial class DesktopMeshService
{
    const int LiveIdleMs=45_000;
    readonly Guid liveInstance=Guid.NewGuid();
    readonly SemaphoreSlim liveWake=new(0,1);
    readonly ConcurrentDictionary<Guid,Task> liveAttempts=new();
    readonly HashSet<string> incomingLive=new(StringComparer.Ordinal);
    readonly Dictionary<string,LotusAnnouncement> incomingAnnouncements=new(StringComparer.Ordinal);
    readonly HashSet<string> activeWorkKeys=new(StringComparer.Ordinal);
    sealed class LiveSelection(LiveLotusPolicy policy)
    {
        internal LiveLotusPolicy Policy {get;}=policy;
        internal CancellationTokenSource Stop {get;}=new();
        internal long LastDemand;
        internal int Demand;
    }
    LiveSelection liveSelection=new(new());
    LiveRoute[] liveRoutes=[];
    AstroRouteHistory? routeHistory;
    Task? liveWorker;
    long liveLastActivity,liveSequence,liveRemoteAccepted,liveLocalAccepted,liveFailed,liveCancelled,liveConnected;
    int liveOutstanding,liveRemoteActive;
    readonly long[] frontendAccepted=new long[3],frontendLocal=new long[3];
    readonly int[] frontendOutstanding=new int[3];
    internal ITranslationService LiveTranslation(AstroComputeRuntime runtime,TranslationFrontend frontend=TranslationFrontend.Live)=>new LiveView(this,runtime,frontend);
    sealed class LiveView(DesktopMeshService owner,AstroComputeRuntime runtime,TranslationFrontend frontend):ITranslationService
    {
        public Task<TranslationResponse> TranslateAsync(TranslationRequest request,CancellationToken ct)=>owner.TranslateLiveAsync(runtime,request,frontend,ct);
    }
    internal void SetLivePolicy(LiveLotusPolicy policy)
    {
        string[] peers=policy.Peers??[];
        if(peers.Length>8||peers.Any(p=>!MeshGraphItem.IsHash(p))||peers.Distinct(StringComparer.Ordinal).Count()!=peers.Length||
            policy.RemoteBudgetMs is <1000 or >15000||policy.AnyRemote&&peers.Length==0)throw new ArgumentException("Invalid live Lotus policy.");
        LiveSelection previous;
        lock(_gate){
            if(peers.Any(pin=>!_peers.Any(p=>p.Pin==pin)))throw new ArgumentException("Select existing private Axons only.");
            previous=Interlocked.Exchange(ref liveSelection,new(policy with{Peers=peers.ToArray()}));
        }
        // Cancel any active disclosures for the old selection, without
        // coupling the local renderer or its WebSocket to network lifetime.
        previous.Stop.Cancel();WakeLive();
    }
    void WakeLive(){try{liveWake.Release();}catch(SemaphoreFullException){}catch(ObjectDisposedException){}}
    void StartLive(AstroComputeRuntime runtime)
    {
        if(liveWorker!=null)return;
        routeHistory=new AstroRouteHistory(Path.Combine(_directory,"astro-routes.rbin"));
        liveWorker=Task.Run(()=>LiveLoopAsync(runtime));
    }
    bool LiveAllowed(LiveSelection selection,string pin)=>
        ReferenceEquals(selection,Volatile.Read(ref liveSelection))&&!selection.Stop.IsCancellationRequested&&
        selection.Policy.AnyRemote&&selection.Policy.Peers?.Contains(pin,StringComparer.Ordinal)==true&&PrivateAllowed(pin);
    string LiveAddress=>"root://id/"+_identity.Pin+"/lotus/"+LotusAnnouncement.LogicalId(_identity.Pin).ToString("N");
    internal object LiveStatus()
    {
        var selection=Volatile.Read(ref liveSelection);var routes=Volatile.Read(ref liveRoutes);
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        lock(_gate)return new {address=LiveAddress,axon="root://id/"+_identity.Pin+"/axon/"+Convert.ToHexString(LotusTranslationProtocol.Scope(_identity.Pin)).ToLowerInvariant(),instance=liveInstance,policy=selection.Policy,
            active=Volatile.Read(ref liveOutstanding)>0||Volatile.Read(ref liveLastActivity)>0&&Environment.TickCount64-Volatile.Read(ref liveLastActivity)<LiveIdleMs,
            outstanding=Volatile.Read(ref liveOutstanding),remoteActive=Volatile.Read(ref liveRemoteActive),
            remoteAccepted=Interlocked.Read(ref liveRemoteAccepted),localAccepted=Interlocked.Read(ref liveLocalAccepted),
            failed=Interlocked.Read(ref liveFailed),cancelled=Interlocked.Read(ref liveCancelled),
            connectionsOpened=Interlocked.Read(ref liveConnected),
            frontends=Enum.GetValues<TranslationFrontend>().Select(f=>new {frontend=f.ToString().ToLowerInvariant(),
                outstanding=Volatile.Read(ref frontendOutstanding[(int)f]),remoteAccepted=Interlocked.Read(ref frontendAccepted[(int)f]),
                localAccepted=Interlocked.Read(ref frontendLocal[(int)f]),remoteEnabled=selection.Policy.Permits(f)}).ToArray(),
            routes=routes.Where(r=>r.Mux.Alive&&LiveAllowed(selection,r.Pin)).Select(r=>{
                var o=r.Offer;return new {pin=r.Pin,active=r.Busy,available=o?.ExpiresUnixMs>now?o.Available:0,
                    prefill=o?.PrefillTokensPerSecond,decode=o?.DecodeTokensPerSecond,exchangeMs=r.ExchangeMs,expires=o?.ExpiresUnixMs};
            }).ToArray(),
            history=(routeHistory?.Snapshot()??[]).Where(s=>_peers.Any(p=>p.Pin==s.Peer)).ToArray(),
            incoming=incomingAnnouncements.Where(x=>x.Value.Expires>now&&_peers.Any(p=>p.Pin==x.Key)).Select(x=>new{
                pin=x.Key,lotus=x.Value.Lotus,instance=x.Value.Instance,demand=x.Value.Demand,
                reportedAccepted=x.Value.Accepted,reportedFailed=x.Value.Failed,reportedLatencyMs=x.Value.ObservedMs,expires=x.Value.Expires}).ToArray()};
    }
    sealed class LiveRoute: IAsyncDisposable
    {
        readonly DesktopMeshService owner;
        readonly AstroComputeRuntime runtime;
        readonly Session session;
        readonly LiveSelection selection;
        readonly byte[] peerCertificate;
        readonly string generation;
        AstroComputeOffer? offer;
        long sent;
        double exchangeMs;
        // Low byte total lanes, next byte ordinary lanes: reserve atomically.
        int busy;
        internal string Pin {get;}
        internal LotusMux Mux {get;}
        internal AstroComputeOffer? Offer=>Volatile.Read(ref offer);
        internal double ExchangeMs=>Volatile.Read(ref exchangeMs);
        internal int Busy=>Volatile.Read(ref busy)&255;
        internal int OrdinaryBusy=>(Volatile.Read(ref busy)>>8)&255;
        internal string Challenge=>session.Challenge;
        internal byte[] Certificate=>peerCertificate;
        internal bool Matches(LiveSelection s,string g)=>ReferenceEquals(s,selection)&&generation==g&&Mux.Alive;
        internal LiveRoute(DesktopMeshService owner,AstroComputeRuntime runtime,Session session,string pin,
            LiveSelection selection,string generation,CancellationToken ct)
        {
            this.owner=owner;this.runtime=runtime;this.session=session;Pin=pin;this.selection=selection;this.generation=generation;
            peerCertificate=session.Tls.RemoteCertificate?.GetRawCertData()??throw new IOException("Missing peer certificate.");
            Mux=new LotusMux(session.Tls,ct,false,ReceiveOffer);
        }
        internal void Start()=>Mux.Start();
        Task ReceiveOffer(byte[] frame)
        {
            if(!owner.LiveAllowed(selection,Pin))throw new IOException("Live Lotus selection withdrawn.");
            using var cert=X509CertificateLoader.LoadCertificate(peerCertificate);
            using var key=cert.GetECDsaPublicKey()??throw new CryptographicException("Provider key.");
            var value=AstroComputeOffer.Verify(frame,Pin,owner._identity.Pin,session.Challenge,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            if(!value.Profile.Span.SequenceEqual(runtime.Profile.Span)||Offer is { } previous&&value.IssuedUnixMs<previous.IssuedUnixMs)
                throw new InvalidDataException("Live offer profile or sequence.");
            long tick=Interlocked.Read(ref sent);
            if(tick!=0)Volatile.Write(ref exchangeMs,Stopwatch.GetElapsedTime(tick).TotalMilliseconds);
            Volatile.Write(ref offer,value);owner.routeHistory?.Offer(value);
            return Task.CompletedTask;
        }
        internal bool TryReserve(TranslationFrontend frontend)
        {
            var o=Offer;
            if(!Mux.Alive||o==null||o.ExpiresUnixMs<=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())return false;
            bool ordinary=frontend!=TranslationFrontend.Live;
            int limit=Math.Min(2,o.Available),prior;
            do{
                prior=Volatile.Read(ref busy);
                if((prior&255)>=limit)return false;
                // Browser and Android share one ordinary lane per peer. If
                // live remote is enabled, do not take the only offered lane.
                if(ordinary&&(((prior>>8)&255)>=1||selection.Policy.Enabled&&limit<2))return false;
            }while(Interlocked.CompareExchange(ref busy,prior+1+(ordinary?256:0),prior)!=prior);
            return true;
        }
        internal void Release(TranslationFrontend frontend)=>Interlocked.Add(ref busy,-1-(frontend==TranslationFrontend.Live?0:256));
        internal async Task Announce(CancellationToken ct)
        {
            if(!owner.LiveAllowed(selection,Pin))throw new IOException("Live Lotus selection withdrawn.");
            var stats=owner.routeHistory?.Get(Pin,runtime.Profile.Span);
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            var announcement=new LotusAnnouncement(LotusAnnouncement.LogicalId(owner._identity.Pin),owner.liveInstance,
                checked((ulong)Interlocked.Increment(ref owner.liveSequence)),now,now+30_000,runtime.Profile,
                Math.Clamp(Volatile.Read(ref selection.Demand),0,64),stats?.Accepted??0,stats?.Failed??0,
                stats?.ObservedMs??0,Math.Min(now,stats?.ObservedAt??0));
            using var key=owner._identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Requester key.");
            Interlocked.Exchange(ref sent,Stopwatch.GetTimestamp());
            await Mux.Control(LotusAnnouncement.Sign(announcement,owner._identity.Pin,Pin,session.Challenge,key),ct);
        }
        public async ValueTask DisposeAsync(){await Mux.DisposeAsync();session.Dispose();}
    }
    async Task<LiveRoute?> OpenLiveRouteAsync(AstroComputeRuntime runtime,LiveSelection selection,string pin,string generation,CancellationToken ct)
    {
        Session? session=null;LiveRoute? route=null;
        try{
            if(!LiveAllowed(selection,pin))return null;
            using var deadline=Deadline(ct,5000);
            var connected=await ConnectAsync(Current(pin),Message("lotus.stream.v1"),deadline.Token);session=connected.Item1;
            if(S(connected.Item2,"op")!="lotus.stream.v1"||!B(connected.Item2,"binary_stream_v1"))
                throw new IOException("Peer does not support a warm Lotus.");
            route=new(this,runtime,session,pin,selection,generation,ct);session=null;
            route.Start();await route.Announce(deadline.Token);
            Interlocked.Increment(ref liveConnected);return route;
        }catch(Exception e) when(e is not OutOfMemoryException){
            if(route!=null)await route.DisposeAsync();session?.Dispose();return null;
        }
    }
    string RouteGenerationFor(string pin)
    {
        var local=Convert.ToHexString(Volatile.Read(ref routeGeneration));
        lock(_gate)return presence.TryGetValue(pin,out var p)?local+Convert.ToHexString(p.Value.RouteGeneration.Span):local;
    }
    internal int WarmRouteCount=>Volatile.Read(ref liveRoutes).Count(r=>r.Mux.Alive&&r.Offer is {Available:>0} o&&o.ExpiresUnixMs>DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
    internal long LiveConnections=>Interlocked.Read(ref liveConnected);
    internal Guid LiveInstance=>liveInstance;
    internal int LiveRemoteActive=>Volatile.Read(ref liveRemoteActive);
    async Task LiveLoopAsync(AstroComputeRuntime runtime)
    {
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(_lifetime.Token,runtime.Stopping);
        var ct=linked.Token;var routes=new List<LiveRoute>();
        try{
            while(!ct.IsCancellationRequested){
                await liveWake.WaitAsync(TimeSpan.FromSeconds(10),ct);
                var selection=Volatile.Read(ref liveSelection);
                var last=Volatile.Read(ref selection.LastDemand);
                bool active=last!=0&&(Volatile.Read(ref selection.Demand)>0||Environment.TickCount64-last<LiveIdleMs);
                foreach(var old in routes.Where(r=>!active||!r.Matches(selection,RouteGenerationFor(r.Pin))||!LiveAllowed(selection,r.Pin)).ToArray()){
                    routes.Remove(old);old.Mux.Abort();await old.DisposeAsync();
                }
                Volatile.Write(ref liveRoutes,routes.ToArray());
                if(active&&runtime.Profile.Length==32&&selection.Policy.AnyRemote){
                    using var refresh=CancellationTokenSource.CreateLinkedTokenSource(ct,selection.Stop.Token);
                    var desired=(selection.Policy.Peers??[]).Where(p=>LiveAllowed(selection,p)).ToArray();
                    // Existing connections refresh their signed offers and
                    // coalesced needs without any per-element discovery.
                    await Task.WhenAll(routes.Select(async r=>{
                        try{await r.Announce(refresh.Token);}catch(Exception){r.Mux.Abort();}
                    }));
                    var opened=await Task.WhenAll(desired.Where(p=>!routes.Any(r=>r.Pin==p&&r.Mux.Alive))
                        .Select(pin=>OpenLiveRouteAsync(runtime,selection,pin,RouteGenerationFor(pin),ct)));
                    foreach(var route in opened.OfType<LiveRoute>()){
                        if(LiveAllowed(selection,route.Pin)&&route.Matches(selection,RouteGenerationFor(route.Pin)))routes.Add(route);
                        else await route.DisposeAsync();
                    }
                    foreach(var dead in routes.Where(r=>!r.Mux.Alive).ToArray()){routes.Remove(dead);await dead.DisposeAsync();}
                    Volatile.Write(ref liveRoutes,routes.ToArray());
                }
                routeHistory?.Flush();
            }
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){}
        finally{
            Volatile.Write(ref liveRoutes,[]);
            foreach(var route in routes)await route.DisposeAsync();
            await Task.WhenAll(liveAttempts.Values.ToArray());
            routeHistory?.Flush();
        }
    }
    // The first need triggers discovery; no request waits for a cold route.
    // Every subsequent element can independently use a current warm offer.
    async Task<TranslationResponse> TranslateLiveAsync(AstroComputeRuntime runtime,TranslationRequest request,TranslationFrontend frontend,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        Interlocked.Exchange(ref liveLastActivity,Environment.TickCount64);
        Interlocked.Increment(ref liveOutstanding);
        Interlocked.Increment(ref frontendOutstanding[(int)frontend]);
        var selection=Volatile.Read(ref liveSelection);
        bool share=selection.Policy.Permits(frontend)&&runtime.Profile.Length==32&&!_lifetime.IsCancellationRequested;
        if(share){
            long last=Interlocked.Exchange(ref selection.LastDemand,Environment.TickCount64);
            Interlocked.Increment(ref selection.Demand);
            // Only consented frontend demand is announced. Local-only
            // browser/mobile use must not activate remote discovery.
            if(last==0||Environment.TickCount64-last>=LiveIdleMs)WakeLive();
        }
        try{
            if(share){
                var routes=Volatile.Read(ref liveRoutes);
                if(routes.Length>0){
                    byte[]? input=null;
                    try{input=LotusTranslationProtocol.EncodeInput(request);}catch(ArgumentException){}catch(InvalidDataException){}
                    if(input!=null){
                        // Budget estimates are deliberately not tokenizer claims.
                        // Short UI labels should not be priced at the entire
                        // 512-token maximum unless their size warrants it.
                        int estimateTokens=Math.Min(request.MaxTokens,Math.Max(16,input.Length*2));
                        var local=runtime.Local.Performance;
                        double localEstimate=local.PromptTokensPerSecond is >0&&local.OutputTokensPerSecond is >0?
                            1000*((input.Length+128d)/local.PromptTokensPerSecond.Value+estimateTokens/local.OutputTokensPerSecond.Value):double.PositiveInfinity;
                        var key=new LotusWorkKey(LotusTranslationProtocol.Scope(_identity.Pin),liveInstance,Guid.NewGuid(),LotusTranslationProtocol.Manifest(runtime.Profile.Span));
                        long end=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()+selection.Policy.RemoteBudgetMs;
                        var ledger=new LotusChunkLedger(1,end);
                        using var cancelLedger=ct.Register(ledger.Cancel);
                        double Estimate(LiveRoute r)
                        {
                            var o=r.Offer;
                            if(o==null||o.ExpiresUnixMs<=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()||!r.Mux.Alive)return double.PositiveInfinity;
                            double predicted=o.EstimateMilliseconds(input.Length,estimateTokens,r.ExchangeMs);
                            var h=routeHistory?.Get(r.Pin,runtime.Profile.Span);
                            if(h!=null&&DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()-h.ObservedAt<86_400_000)
                            {
                                if(h.Accepted>=3)predicted=.75*predicted+.25*h.ObservedMs;
                                predicted*=1+2d*h.Failed/Math.Max(1d,h.Accepted+h.Failed);
                            }
                            return predicted;
                        }
                        foreach(var route in routes.Where(r=>LiveAllowed(selection,r.Pin)&&r.Matches(selection,RouteGenerationFor(r.Pin))).OrderBy(Estimate)){
                            ct.ThrowIfCancellationRequested();
                            double estimate=Estimate(route);long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                            if(!double.IsFinite(estimate)||estimate+250>=end-now||
                                !selection.Policy.PreferRemote&&LocalAvailable(runtime.Local.Capacity,frontend)&&estimate>=localEstimate||
                                !route.TryReserve(frontend))continue;
                            long expires=Math.Min(end,now+Math.Clamp((long)(estimate*2+1000),1000,selection.Policy.RemoteBudgetMs));
                            var claim=ledger.Claim(0,route.Pin,now,expires);
                            if(claim==null){route.Release(frontend);break;}
                            var response=new TaskCompletionSource<string?>(TaskCreationOptions.RunContinuationsAsynchronously);
                            Guid attempt=Guid.NewGuid();
                            var task=Task.Run(()=>RunLiveAttemptAsync(runtime,selection,route,key,input,request.MaxTokens,claim,ledger,response,frontend,ct));
                            liveAttempts[attempt]=task;
                            _=task.ContinueWith(_=>liveAttempts.TryRemove(attempt,out var ignored),CancellationToken.None,TaskContinuationOptions.ExecuteSynchronously,TaskScheduler.Default);
                            var translated=await response.Task.WaitAsync(ct);
                            if(translated!=null){
                                Interlocked.Increment(ref liveRemoteAccepted);
                                Interlocked.Increment(ref frontendAccepted[(int)frontend]);
                                return new TranslationResponse{Translation=translated,SourceLang=request.SourceLang??"auto",TargetLang=request.TargetLang,ElapsedMs=Math.Max(0,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()-now)};
                            }
                            ledger.Abandon(claim);
                        }
                    }
                }
            }
            // Same actual provider and live slot budget, no batch/discovery
            // wait, no disk operation and no additional local network hop.
            var fallback=frontend==TranslationFrontend.Live?(ITranslationService)runtime.Local:runtime.Local.Standard;
            var value=await fallback.TranslateAsync(request,ct);
            Interlocked.Increment(ref liveLocalAccepted);
            Interlocked.Increment(ref frontendLocal[(int)frontend]);return value;
        }catch(OperationCanceledException) when(ct.IsCancellationRequested){Interlocked.Increment(ref liveCancelled);throw;}
        catch{Interlocked.Increment(ref liveFailed);throw;}
        finally{
            if(share){Interlocked.Exchange(ref selection.LastDemand,Environment.TickCount64);Interlocked.Decrement(ref selection.Demand);}
            Interlocked.Exchange(ref liveLastActivity,Environment.TickCount64);Interlocked.Decrement(ref liveOutstanding);
            Interlocked.Decrement(ref frontendOutstanding[(int)frontend]);
        }
    }
    static bool LocalAvailable(AstroOperationCapacity c,TranslationFrontend frontend)=>
        frontend==TranslationFrontend.Live?c.Active<c.ReservedRealtime:
        c.Active<c.Capacity&&c.StandardActive+c.RemoteActive<c.Capacity-c.ReservedRealtime;
    async Task RunLiveAttemptAsync(AstroComputeRuntime runtime,LiveSelection selection,LiveRoute route,LotusWorkKey key,
        byte[] input,int maxTokens,ChunkClaim claim,LotusChunkLedger ledger,TaskCompletionSource<string?> response,TranslationFrontend frontend,CancellationToken caller)
    {
        Interlocked.Increment(ref liveRemoteActive);
        long started=Stopwatch.GetTimestamp();LotusMux.Lane? lane=null;
        bool accepted=false;
        try{
            using var attempt=CancellationTokenSource.CreateLinkedTokenSource(caller,selection.Stop.Token,route.Mux.Token,_lifetime.Token);
            attempt.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1,claim.ExpiresUnixMs-DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())));
            void Authorize(){if(!selection.Policy.Permits(frontend)||!LiveAllowed(selection,route.Pin))throw new IOException("Live Lotus selection withdrawn.");}
            Authorize();lane=route.Mux.Open(key.Request);
            await ExecuteWorkAsync(lane.Wire,route.Pin,route.Challenge,route.Certificate,runtime,key,input,maxTokens,claim,ledger,
                translated=>{accepted=true;response.TrySetResult(translated);},Authorize,attempt.Token);
            using var end=Deadline(attempt.Token,2000);
            await lane.WaitEnd(end.Token);
        }catch(Exception e) when(e is not OutOfMemoryException){
            if(!accepted){
                if(!caller.IsCancellationRequested&&!selection.Stop.IsCancellationRequested)
                    routeHistory?.Result(route.Pin,runtime.Profile.Span,false,Stopwatch.GetElapsedTime(started).TotalMilliseconds);
                response.TrySetResult(null);
                if(lane!=null)await lane.CancelRemote();
            }
        }finally{
            lane?.Dispose();route.Release(frontend);Interlocked.Decrement(ref liveRemoteActive);
            response.TrySetResult(null);
        }
    }
    bool TryOpenIncomingLive(string member)
    {
        lock(_gate){
            // Leave listener slots for presence, knowledge, and ordinary peers.
            return incomingLive.Count<4&&incomingLive.Add(member);
        }
    }
    async Task ServeLiveMuxAsync(SslStream tls,string member,string challenge,byte[] memberCertificate,
        AstroComputeRuntime runtime,long epoch,CancellationToken ct)
    {
        LotusAnnouncement? announced=null;
        LotusMux? mux=null;
        using var certificate=X509CertificateLoader.LoadCertificate(memberCertificate);
        try{
            async Task Control(byte[] frame)
            {
                if(!ComputeAllowed(member,runtime,epoch)||!runtime.Budget.Policy.Enabled)throw new IOException("Live compute revoked.");
                using var key=certificate.GetECDsaPublicKey()??throw new CryptographicException("Member key.");
                var a=LotusAnnouncement.Verify(frame,member,_identity.Pin,challenge,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
                if(!a.Profile.Span.SequenceEqual(runtime.Profile.Span)||announced is { } old&&(a.Instance!=old.Instance||a.Sequence<=old.Sequence))
                    throw new InvalidDataException("Live Lotus revision or profile.");
                Volatile.Write(ref announced,a);
                int free;
                lock(_gate){
                    incomingAnnouncements[member]=a;
                    int active=activeComputePeers.GetValueOrDefault(member);
                    free=Math.Max(0,2-active);
                    var policy=runtime.Budget.Policy;
                    if(policy.ReciprocalOnly){
                        var balance=ContributionFor(member);free=(int)Math.Min(free,Math.Max(0,balance.Received+policy.StarterOperations-balance.Provided-active));
                    }
                    if(contributionLedger is not {Writable:true})free=0;
                }
                var offer=runtime.Offer(_identity.Pin,member);
                using var ownerKey=_identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Provider key.");
                await mux!.Control(AstroComputeOffer.Sign(offer with{Available=Math.Min(free,offer.Available)},challenge,ownerKey),ct);
            }
            async Task Open(LotusMux.Lane lane,byte[] dispatch)
            {
                var a=Volatile.Read(ref announced)??throw new InvalidDataException("Missing Lotus announcement.");
                var request=LotusTranslationProtocol.ReadDispatch(dispatch).Request;
                if(request.Key.Request!=lane.Id||request.Key.Instance!=a.Instance)throw new InvalidDataException("Live work correlation.");
                using var deadline=Deadline(lane.Token,35_000);
                await ServeWorkAsync(lane.Wire,member,challenge,memberCertificate,runtime,epoch,dispatch,a,deadline.Token);
            }
            mux=new LotusMux(tls,ct,true,Control,Open);mux.Start();await mux.Completion;
        }finally{
            if(mux!=null)await mux.DisposeAsync();
            lock(_gate)incomingAnnouncements.Remove(member);
        }
    }
}
