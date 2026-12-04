// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Diagnostics;
using System.Net.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Binary;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;
using Wds.Roots.Tree;

namespace Wds.Roots.Host;

internal sealed record LotusBatchRequest(string[] Texts,string? SourceLang,string TargetLang,string[] Peers,
    int MaxTokens=128,int DeadlineMs=30_000,bool LocalFallback=true);
internal sealed record LotusBatchItem(int Index,string? Translation,string? Provider,long Attempt,string? Error);
internal sealed record LotusBatchResult(Guid Instance,LotusBatchItem[] Items,int RemoteAccepted,int LocalAccepted);

internal sealed partial class DesktopMeshService
{
    AstroComputeRuntime? compute;
    // Separate from Astro status and knowledge. Session-local consent is
    // deliberately off again at host restart; no automatic compute grant.
    readonly Dictionary<string,long> computeGrants=new(StringComparer.Ordinal);
    readonly Dictionary<string,int> activeComputePeers=new(StringComparer.Ordinal);
    long grantEpoch;
    ContributionLedger? contributionLedger;
    string contributionError="";
    void OpenContributionLedger()
    {
        try{contributionLedger=new ContributionLedger(Path.Combine(_directory,"lotus-contributions.rbin"),_identity.Pin);}
        catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or CryptographicException or InvalidDataException){
            contributionError=e.GetType().Name;
            Console.Error.WriteLine("Local contribution ledger unavailable: "+e.GetType().Name);
        }
    }
    internal BilateralContribution ContributionFor(string pin)=>contributionLedger?.For(pin)??new(0,0);
    bool ReciprocityAllows(string peer,AstroSharePolicy policy)
    {
        if(contributionLedger is not {Writable:true})return false;
        var balance=contributionLedger.For(peer);
        return !policy.ReciprocalOnly||balance.Provided+activeComputePeers.GetValueOrDefault(peer)<balance.Received+policy.StarterOperations;
    }
    readonly SemaphoreSlim batchGate=new(1,1);
    internal void AttachCompute(AstroComputeRuntime runtime){Volatile.Write(ref compute,runtime);StartLive(runtime);}
    internal void SetComputePolicy(AstroSharePolicy policy)
    {
        var runtime=Volatile.Read(ref compute)??throw new InvalidOperationException("Compute provider unavailable.");
        runtime.Budget.SetPolicy(policy);
        if(policy.Enabled)KickCognitive();
    }
    internal AstroSharePolicy SetBoundCognitive(bool enabled)
    {
        var runtime=Volatile.Read(ref compute)??throw new InvalidOperationException("Compute provider unavailable.");
        var policy=runtime.Budget.UpdatePolicy(p=>p with{AllowBoundCognitive=enabled,Enabled=p.Enabled||enabled});
        KickCognitive();return policy;
    }
    internal void SetComputeGrant(string pin,bool enabled)
    {
        lock(_gate)
        {
            if(!MeshGraphItem.IsHash(pin))throw new ArgumentException("Invalid Axon identity.");
            if(_peers.Any(p=>p.Pin==pin)){
                if(enabled)computeGrants[pin]=checked(++grantEpoch);else computeGrants.Remove(pin);
            }else if(EncounterAllowed(pin)||!enabled&&cognitiveEncounterGrants.ContainsKey(pin)){
                if(enabled)cognitiveEncounterGrants[pin]=checked(++grantEpoch);else cognitiveEncounterGrants.Remove(pin);
            }else throw new ArgumentException("Unknown bound Axon.");
            if(enabled){cognitiveRevoked.Remove(pin);cognitivePairing?.AllowReenrollment(pin);}
            else{cognitiveRevoked.Add(pin);cognitivePairing?.Revoke(pin);}
        }
        if(enabled)KickCognitive();
    }
    void RemoveComputeGrant(string pin){computeGrants.Remove(pin);cognitiveRevoked.Add(pin);}
    internal object ComputeStatus()
    {
        var runtime=Volatile.Read(ref compute);
        var capacity=runtime?.Capacity();
        lock(_gate)return new {available=runtime?.Profile.Length==32,capacity,
            peers=_peers.Select(p=>new {pin=p.Pin,grant=computeGrants.ContainsKey(p.Pin),active=activeComputePeers.ContainsKey(p.Pin),
                contribution=ContributionFor(p.Pin),reciprocalEligible=runtime!=null&&ReciprocityAllows(p.Pin,runtime.Budget.Policy)}).ToArray(),
            retainedReceipts=contributionLedger?.Count??0,ledgerWritable=contributionLedger?.Writable??false,ledgerError=contributionError,remoteExecution="explicit_private_translation_batch"};
    }
    internal int RetainedReceiptCount=>contributionLedger?.Count??0;
    bool ComputeAllowed(string member,AstroComputeRuntime runtime,long epoch)
    {
        lock(_gate)return _enabled&&_lan&&ReferenceEquals(compute,runtime)&&!runtime.Stopping.IsCancellationRequested&&
            _peers.Any(p=>p.Pin==member)&&computeGrants.TryGetValue(member,out long value)&&value==epoch;
    }
    (AstroComputeRuntime Runtime,long Epoch)? ComputeAccess(string member)
    {
        lock(_gate)
        {
            var runtime=compute;
            if(runtime==null||runtime.Profile.Length!=32||!ReciprocityAllows(member,runtime.Budget.Policy))return null;
            long? permit=computeGrants.TryGetValue(member,out long epoch)?epoch:null;
            var access=runtime.Access(AstroCapability.Translation,PrivateAllowed(member),permit,
                reciprocalEligible:ReciprocityAllows(member,runtime.Budget.Policy));
            return access.Allowed?(runtime,access.Permit!.Value):null;
        }
    }
    void RequireCompute(string member,AstroComputeRuntime runtime,long epoch,CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if(!ComputeAllowed(member,runtime,epoch)||!runtime.MayContinue())throw new IOException("Compute grant or resource budget withdrawn.");
    }
    bool RetainReceipt(byte[] receipt,byte[] lease,byte[] ownerCertificate,byte[] workerCertificate)
    {
        try{
            bool recorded=contributionLedger?.Record(lease,receipt,ownerCertificate,workerCertificate)==true;
            if(!recorded)Volatile.Write(ref contributionError,"storage_unavailable_or_quota");
            return recorded;
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or CryptographicException or InvalidDataException or ArgumentException){
            Volatile.Write(ref contributionError,e.GetType().Name);return false;
        }
    }
    async Task ServeComputeOfferAsync(SslStream tls,string member,string challenge,AstroComputeRuntime runtime,long epoch,CancellationToken ct)
    {
        if(!ComputeAllowed(member,runtime,epoch)||!runtime.Budget.Policy.Enabled)throw new IOException("Compute permission revoked.");
        using var key=_identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Missing provider key.");
        byte[] bytes=AstroComputeOffer.Sign(runtime.Offer(_identity.Pin,member),challenge,key);
        await WriteBinaryAsync(tls,bytes,ct);
    }
    Task ServeComputeAsync(SslStream tls,string member,string challenge,byte[] memberCertificate,
        AstroComputeRuntime runtime,long epoch,CancellationToken ct)=>
        ServeWorkAsync(DirectWire(tls),member,challenge,memberCertificate,runtime,epoch,null,null,ct);
    async Task ServeWorkAsync(WorkWire wire,string member,string challenge,byte[] memberCertificate,
        AstroComputeRuntime runtime,long epoch,byte[]? dispatch,LotusAnnouncement? announcement,CancellationToken ct)
    {
        lock(_gate)
        {
            if(!ComputeAllowed(member,runtime,epoch)||!ReciprocityAllows(member,runtime.Budget.Policy)||activeComputePeers.GetValueOrDefault(member)>=2)throw new IOException("Peer compute already active or revoked.");
            activeComputePeers[member]=activeComputePeers.GetValueOrDefault(member)+1;
        }
        byte[]? acceptedReceipt=null;string? workId=null;
        try
        {
            var (request,chunk,fence)=LotusTranslationProtocol.ReadDispatch(dispatch??await wire.Read(2048,ct));
            long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if(announcement!=null&&(request.Key.Instance!=announcement.Instance||announcement.Expires<=now||!request.Profile.Span.SequenceEqual(announcement.Profile.Span))||
                request.Session!=LotusTranslationProtocol.Session(challenge)||request.Idempotency!=request.Key.Request||
                request.Capability!=1||request.MaxUnits is <1 or >LotusTranslationProtocol.MaxTokens||
                request.DeadlineUnixMs<=now||request.DeadlineUnixMs-now>30_000||
                !request.Key.Scope.Span.SequenceEqual(LotusTranslationProtocol.Scope(member))||
                !request.Profile.Span.SequenceEqual(runtime.Profile.Span)||
                !request.Key.Manifest.Span.SequenceEqual(LotusTranslationProtocol.Manifest(runtime.Profile.Span)))
                throw new InvalidDataException("Lotus dispatch scope/profile/deadline.");
            lock(_gate){
                string id=ContributionLedger.Id(request.Key,chunk);
                if(contributionLedger?.Contains(request.Key,chunk)==true||!activeWorkKeys.Add(id))
                    throw new InvalidDataException("Already accepted or active contribution.");
                workId=id;
            }
            byte[] input=await wire.Read(LotusTranslationProtocol.MaxInputBytes+44,ct);
            if(input.Length!=request.InputBytes||!CryptographicOperations.FixedTimeEquals(SHA256.HashData(input),request.Input.Span))
                throw new InvalidDataException("Lotus input digest.");
            var translation=LotusTranslationProtocol.ReadInput(input,(int)request.MaxUnits);
            RequireCompute(member,runtime,epoch,ct);
            using var reservation=runtime.Reserve()??throw new IOException("Provider capacity unavailable.");
            using var job=CancellationTokenSource.CreateLinkedTokenSource(ct,runtime.Stopping);
            long remaining=request.DeadlineUnixMs-DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
            if(remaining<=0)throw new IOException("Lotus deadline expired.");
            job.CancelAfter(TimeSpan.FromMilliseconds(remaining));
            var table=LotusTranslationProtocol.Dictionary(member,_identity.Pin);
            uint owner=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(member));
            uint worker=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(_identity.Pin));
            var lease=new LotusLeaseRecord(request.Key,Guid.NewGuid(),table.Digest,worker,worker,
                LotusTranslationProtocol.Resource(_identity.Pin),fence,request.DeadlineUnixMs,1,0);
            using var providerKey=_identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Missing provider key.");
            byte[] leaseBytes=LotusWorkRecords.Encode(lease,providerKey);
            // A disconnected requester or premature receipt cancels the
            // actual provider call; exactly one bounded read runs alongside it.
            Task<byte[]> acknowledgement=wire.Read(2048,job.Token);
            async Task Watch()
            {
                try{
                    while(!job.IsCancellationRequested)
                    {
                        if(!ComputeAllowed(member,runtime,epoch)||!runtime.MayContinue()){job.Cancel();break;}
                        await Task.Delay(250,job.Token);
                    }
                }catch(OperationCanceledException) when(job.IsCancellationRequested){}
            }
            Task watch=Watch();
            Task<TranslationResponse>? inference=null;
            try
            {
                inference=runtime.Local.TranslateRemoteAsync(translation,async token=>{
                    RequireCompute(member,runtime,epoch,token);
                    // The provider operation slot is now reserved atomically.
                    await wire.Write(leaseBytes,token);
                },job.Token);
                if(await Task.WhenAny(inference,acknowledgement)!=inference)
                {
                    job.Cancel();try{await inference;}catch(Exception){}
                    throw new IOException("Requester disconnected or acknowledged prematurely.");
                }
                var result=await inference;
                RequireCompute(member,runtime,epoch,job.Token);
                byte[] payload=LotusTranslationProtocol.EncodeOutput(result.Translation);
                var completed=new LotusChunkRecord(request.Key,lease.Lease,chunk,0,fence,SHA256.HashData(payload),
                    (uint)payload.Length,runtime.Profile,true);
                await wire.Write(LotusWorkRecords.Encode(completed),job.Token);
                await wire.Write(payload,job.Token);
                byte[] receiptBytes=await acknowledgement;
                using var certificate=X509CertificateLoader.LoadCertificate(memberCertificate);
                using var memberKey=certificate.GetECDsaPublicKey()??throw new CryptographicException("Missing requester key.");
                var receipt=LotusWorkRecords.VerifyReceipt(receiptBytes,table,MeshIdentitySchemes.TlsCertificateSha256,
                    Convert.FromHexString(member),memberKey,request.Key);
                if(receipt.Owner!=owner||receipt.Contributor!=worker||receipt.Lease!=lease.Lease||receipt.Fence!=fence||
                    receipt.Chunk!=chunk||!receipt.Result.Span.SequenceEqual(completed.Payload.Span)||
                    receipt.MeterUnit!=1||receipt.Metered!=1||receipt.AcceptedUnixMs>lease.ExpiresUnixMs)
                    throw new InvalidDataException("Contribution receipt mismatch.");
                // Acceptance does not prove truth or create money/credit.
                if(RetainReceipt(receiptBytes,leaseBytes,memberCertificate,_identity.Certificate.RawData))acceptedReceipt=receiptBytes;
            }
            finally
            {
                job.Cancel();
                // Do not free a resource reservation until the underlying
                // call has unwound, even if its socket is cancelled.
                if(inference!=null)try{await inference;}catch(Exception){}
                try{await acknowledgement;}catch(Exception){}
                await watch;
            }
        }
        finally{lock(_gate){if(workId!=null)activeWorkKeys.Remove(workId);int remaining=activeComputePeers.GetValueOrDefault(member)-1;if(remaining<=0)activeComputePeers.Remove(member);else activeComputePeers[member]=remaining;}}
        // Acknowledgment follows release of provider and peer reservations.
        if(acceptedReceipt!=null)await wire.Write(LotusTranslationProtocol.EncodeReceiptAck(acceptedReceipt),ct);
    }

    sealed class ComputeRoute(string pin,AstroComputeOffer offer,double exchangeMs)
    {
        public string Pin=>pin;
        public AstroComputeOffer Offer=>offer;
        public double ExchangeMs=>exchangeMs;
        public int Busy;
    }
    // Explicit local browse only. No input text, public/private identity
    // aliasing, or implicit compute grants. Limit concurrent browse to one.
    readonly SemaphoreSlim offerBrowse=new(1,1);
    internal async Task<object[]> BrowseComputeOffersAsync(string[] peers,CancellationToken token)
    {
        if(peers==null||peers.Length>8||peers.Any(p=>!MeshGraphItem.IsHash(p))||
            peers.Distinct(StringComparer.Ordinal).Count()!=peers.Length)throw new ArgumentException("Invalid offer peers.");
        var runtime=Volatile.Read(ref compute)??throw new InvalidOperationException("Compute provider unavailable.");
        lock(_gate)if(peers.Any(pin=>!_peers.Any(p=>p.Pin==pin)))throw new ArgumentException("Select existing private Axons.");
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(token,_lifetime.Token,runtime.Stopping);
        if(!await offerBrowse.WaitAsync(0,linked.Token))throw new InvalidOperationException("Offer browse already active.");
        try{
            var results=await Task.WhenAll(peers.Select(async pin=>{
                var route=await ProbeComputeAsync(pin,runtime,linked.Token);
                return (object)new {pin,eligible=route!=null,
                    available=route?.Offer.Available??0,prefill=route?.Offer.PrefillTokensPerSecond,
                    decode=route?.Offer.DecodeTokensPerSecond,exchangeMs=route?.ExchangeMs,
                    expiresUnixMs=route?.Offer.ExpiresUnixMs,
                    profile=route==null?null:Convert.ToHexString(route.Offer.Profile.Span).ToLowerInvariant()};
            }));
            linked.Token.ThrowIfCancellationRequested();return results;
        }finally{offerBrowse.Release();}
    }
    async Task<ComputeRoute?> ProbeComputeAsync(string pin,AstroComputeRuntime runtime,CancellationToken ct)
    {
        try
        {
            RequirePrivate(pin,ct);
            long start=Stopwatch.GetTimestamp();
            using var deadline=Deadline(ct,5000);
            var connected=await OpenAxonAsync(pin,AxonCapability.Translation,Message("lotus.compute.offer.v1"),deadline.Token);
            using var session=connected.Item1;
            if(S(connected.Item2,"op")!="lotus.compute.offer.v1"||!B(connected.Item2,"binary_compute_v1"))return null;
            byte[] frame=await ReadBinaryAsync(session.Tls,AstroComputeOffer.MaxBytes,deadline.Token);
            using var cert=X509CertificateLoader.LoadCertificate(session.Tls.RemoteCertificate!.GetRawCertData());
            using var key=cert.GetECDsaPublicKey()??throw new CryptographicException("Missing provider key.");
            var offer=AstroComputeOffer.Verify(frame,pin,_identity.Pin,session.Challenge,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
            routeHistory?.Offer(offer);
            if(!offer.Profile.Span.SequenceEqual(runtime.Profile.Span)||offer.Available==0||!PrivateAllowed(pin))return null;
            return new(pin,offer,Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }
        catch(Exception e) when(e is IOException or InvalidDataException or OperationCanceledException or CryptographicException or
            ArgumentException or InvalidOperationException or System.Net.Sockets.SocketException or System.Security.Authentication.AuthenticationException or OverflowException)
        {return null;}
    }
    async Task<string> ExecuteRemoteChunkAsync(ComputeRoute route,AstroComputeRuntime runtime,LotusWorkKey key,
        byte[] input,int maxTokens,ChunkClaim claim,LotusChunkLedger ledger,CancellationToken ct)
    {
        RequirePrivate(route.Pin,ct);
        var connected=await OpenAxonAsync(route.Pin,AxonCapability.Translation,Message("lotus.translate.v1"),ct);
        using var session=connected.Item1;
        if(S(connected.Item2,"op")!="lotus.translate.v1"||!B(connected.Item2,"binary_compute_v1"))throw new IOException("Peer compute unsupported.");
        return await ExecuteWorkAsync(DirectWire(session.Tls),route.Pin,session.Challenge,session.Tls.RemoteCertificate!.GetRawCertData(),
            runtime,key,input,maxTokens,claim,ledger,null,null,ct);
    }

    async Task<string> ExecuteWorkAsync(WorkWire wire,string peer,string challenge,byte[] peerCertificate,
        AstroComputeRuntime runtime,LotusWorkKey key,byte[] input,int maxTokens,ChunkClaim claim,LotusChunkLedger ledger,
        Action<string>? accepted,Action? authorize,CancellationToken ct)
    {
        RequirePrivate(peer,ct);authorize?.Invoke();long started=Stopwatch.GetTimestamp();
        var table=LotusTranslationProtocol.Dictionary(_identity.Pin,peer);
        uint owner=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(_identity.Pin));
        uint worker=table.Find(MeshIdentitySchemes.TlsCertificateSha256,Convert.FromHexString(peer));
        var request=new LotusRequestRecord(key,LotusTranslationProtocol.Session(challenge),key.Request,
            SHA256.HashData(input),runtime.Profile,claim.ExpiresUnixMs,1,(uint)maxTokens,(uint)input.Length);
        await wire.Write(LotusTranslationProtocol.EncodeDispatch(request,(uint)claim.Chunk,(ulong)claim.Epoch),ct);
        authorize?.Invoke();ct.ThrowIfCancellationRequested();
        await wire.Write(input,ct);
        using var cert=X509CertificateLoader.LoadCertificate(peerCertificate);
        using var providerKey=cert.GetECDsaPublicKey()??throw new CryptographicException("Missing provider key.");
        byte[] leaseFrame=await wire.Read(2048,ct);
        var lease=LotusWorkRecords.VerifyLease(leaseFrame,table,MeshIdentitySchemes.TlsCertificateSha256,
            Convert.FromHexString(peer),providerKey,key,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());
        if(lease.Owner!=worker||lease.Worker!=worker||lease.Fence!=(ulong)claim.Epoch||lease.Units!=1||lease.Priority!=0||
            lease.ExpiresUnixMs!=claim.ExpiresUnixMs||!lease.Resource.Span.SequenceEqual(LotusTranslationProtocol.Resource(peer)))
            throw new InvalidDataException("Provider lease mismatch.");
        var chunk=LotusWorkRecords.ReadChunk(await wire.Read(2048,ct));
        byte[] output=await wire.Read(20+LotusTranslationProtocol.MaxOutputBytes,ct);
        if(!LotusTranslationProtocol.SameKey(chunk.Key,key)||chunk.Chunk!=(uint)claim.Chunk||chunk.Lease!=lease.Lease||
            chunk.Sequence!=0||!chunk.Terminal||chunk.Fence!=lease.Fence||!chunk.Profile.Span.SequenceEqual(runtime.Profile.Span)||
            !LotusWorkRecords.VerifyPayload(chunk,output))throw new InvalidDataException("Invalid Lotus result.");
        string translated=LotusTranslationProtocol.ReadOutput(output);
        RequirePrivate(peer,ct);authorize?.Invoke();
        long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var receipt=new LotusReceiptRecord(key,lease.Lease,table.Digest,owner,worker,chunk.Chunk,chunk.Fence,chunk.Payload,now,1,1);
        using var ownerKey=_identity.Certificate.GetECDsaPrivateKey()??throw new CryptographicException("Missing requester key.");
        byte[] receiptBytes=LotusWorkRecords.Encode(receipt,ownerKey);
        ct.ThrowIfCancellationRequested();
        if(ledger.Accept(claim,output,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())==null)throw new IOException("Stale or duplicate result.");
        routeHistory?.Result(peer,runtime.Profile.Span,true,Stopwatch.GetElapsedTime(started).TotalMilliseconds);
        // Release the live renderer before the durable receipt/ack boundary.
        accepted?.Invoke(translated);
        // Acceptance is not retried if local receipt storage is unavailable.
        RetainReceipt(receiptBytes,leaseFrame,_identity.Certificate.RawData,cert.RawData);
        // Result acceptance is authoritative at the requester. Loss of the
        // receipt acknowledgement does not execute this accepted chunk again.
        try
        {
            using var ackDeadline=Deadline(ct,2000);
            await wire.Write(receiptBytes,ackDeadline.Token);
            byte[] ack=await wire.Read(128,ackDeadline.Token);
            if(!LotusTranslationProtocol.VerifyReceiptAck(ack,receiptBytes))throw new InvalidDataException("Invalid receipt acknowledgment.");
        }
        catch(Exception e) when(e is IOException or InvalidDataException or OperationCanceledException or ObjectDisposedException or InvalidOperationException or System.Net.Sockets.SocketException){}
        return translated;
    }

    internal async Task<LotusBatchResult> TranslateBatchAsync(LotusBatchRequest request,CancellationToken token)
    {
        if(request.Texts is not {Length:>=1 and <=32}||request.Peers==null||request.Peers.Length>8||
            request.Peers.Any(p=>!MeshGraphItem.IsHash(p))||request.Peers.Distinct(StringComparer.Ordinal).Count()!=request.Peers.Length||
            request.DeadlineMs is <1000 or >60_000||request.MaxTokens is <1 or >LotusTranslationProtocol.MaxTokens)
            throw new ArgumentException("Invalid Lotus batch.");
        var runtime=Volatile.Read(ref compute)??throw new InvalidOperationException("Translation runtime unavailable.");
        var inputs=request.Texts.Select(text=>LotusTranslationProtocol.EncodeInput(new TranslationRequest{
            Text=text??"",SourceLang=request.SourceLang,TargetLang=request.TargetLang,MaxTokens=request.MaxTokens})).ToArray();
        if(inputs.Sum(x=>x.Length)>128*1024)throw new ArgumentException("Lotus batch byte limit.");
        lock(_gate)if(request.Peers.Any(pin=>!_peers.Any(p=>p.Pin==pin)))throw new ArgumentException("Select existing private Axons only.");
        using var linked=CancellationTokenSource.CreateLinkedTokenSource(token,_lifetime.Token,runtime.Stopping);
        if(!await batchGate.WaitAsync(0,linked.Token))throw new InvalidOperationException("Another explicit Lotus batch is active.");
        try
        {
            linked.CancelAfter(request.DeadlineMs);var ct=linked.Token;
            long until=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds()+request.DeadlineMs;
            Guid instance=Guid.NewGuid();
            var ledger=new LotusChunkLedger(inputs.Length,until);
            using var cancelLedger=ct.Register(ledger.Cancel);
            var results=new LotusBatchItem?[inputs.Length];
            var routes=runtime.Profile.Length==32&&request.Peers.Length>0?
                (await Task.WhenAll(request.Peers.Select(pin=>ProbeComputeAsync(pin,runtime,ct)))).OfType<ComputeRoute>().ToArray():[];
            var scope=LotusTranslationProtocol.Scope(_identity.Pin);
            var manifest=runtime.Profile.Length==32?LotusTranslationProtocol.Manifest(runtime.Profile.Span):new byte[32];
            // Local batch arbitration only. Notify waiters when a provider
            // finishes; never add a polling queue to the live renderer path.
            var routeGate=new object();
            var routeChanged=new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            void Release(ComputeRoute route)
            {
                lock(routeGate)
                {
                    route.Busy=0;var previous=routeChanged;
                    routeChanged=new(TaskCreationOptions.RunContinuationsAsynchronously);previous.TrySetResult();
                }
            }
            async ValueTask Run(int index,CancellationToken work)
            {
                var id=Guid.NewGuid();var key=new LotusWorkKey(scope,instance,id,manifest);
                long attempt=0;string error="no_eligible_provider";
                var ordered=routes.OrderBy(route=>route.Offer.EstimateMilliseconds(inputs[index].Length,request.MaxTokens,route.ExchangeMs)).ToArray();
                var attempted=new HashSet<string>(StringComparer.Ordinal);
                while(true)
                {
                    work.ThrowIfCancellationRequested();
                    long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    ComputeRoute? route=null;double estimate=0;Task? wait=null;
                    lock(routeGate)
                    {
                        foreach(var candidate in ordered)
                        {
                            double ms=candidate.Offer.EstimateMilliseconds(inputs[index].Length,request.MaxTokens,candidate.ExchangeMs);
                            if(attempted.Contains(candidate.Pin)||candidate.Offer.ExpiresUnixMs<=now||!double.IsFinite(ms)||
                                ms+500>Math.Min(until-now,14_000))continue;
                            if(candidate.Busy!=0){wait=routeChanged.Task;continue;}
                            candidate.Busy=1;attempted.Add(candidate.Pin);route=candidate;estimate=ms;break;
                        }
                    }
                    if(route==null)
                    {
                        if(wait==null||request.LocalFallback)break;
                        await wait.WaitAsync(work);continue;
                    }
                    ChunkClaim? claim=null;
                    try
                    {
                        long expiry=Math.Min(until,now+Math.Clamp((long)(estimate*1.5+1500),3000,15_000));
                        claim=ledger.Claim(index,route.Pin,now,expiry);
                        if(claim==null)break;
                        attempt=claim.Epoch;
                        using var deadline=CancellationTokenSource.CreateLinkedTokenSource(work);
                        deadline.CancelAfter(TimeSpan.FromMilliseconds(Math.Max(1,expiry-DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())));
                        string value=await ExecuteRemoteChunkAsync(route,runtime,key,inputs[index],request.MaxTokens,claim,ledger,deadline.Token);
                        results[index]=new(index,value,route.Pin,attempt,null);return;
                    }
                    catch(Exception e) when(e is IOException or InvalidDataException or OperationCanceledException or CryptographicException or
                        ArgumentException or InvalidOperationException or System.Net.Sockets.SocketException or System.Security.Authentication.AuthenticationException or OverflowException)
                    {error="remote_attempt_failed";if(claim!=null){ledger.Abandon(claim);if(!work.IsCancellationRequested)routeHistory?.Result(route.Pin,runtime.Profile.Span,false,0);}work.ThrowIfCancellationRequested();}
                    finally{Release(route);}
                }
                if(request.LocalFallback)
                {
                    long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
                    var claim=ledger.Claim(index,"local",now,until);
                    if(claim!=null)
                    {
                        attempt=claim.Epoch;
                        try
                        {
                            var value=await runtime.Local.Standard.TranslateAsync(LotusTranslationProtocol.ReadInput(inputs[index],request.MaxTokens),work);
                            byte[] output=LotusTranslationProtocol.EncodeOutput(value.Translation);
                            if(ledger.Accept(claim,output,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds())!=null)
                            {results[index]=new(index,value.Translation,"local",attempt,null);return;}
                        }
                        catch(Exception e) when(e is not OutOfMemoryException){work.ThrowIfCancellationRequested();}
                        ledger.Abandon(claim);error="local_attempt_failed";
                    }
                }
                results[index]=new(index,null,null,attempt,error);
            }
            try{await Parallel.ForEachAsync(Enumerable.Range(0,inputs.Length),new ParallelOptions{MaxDegreeOfParallelism=4,CancellationToken=ct},Run);}
            catch(OperationCanceledException) when(ct.IsCancellationRequested&&!token.IsCancellationRequested&&!_lifetime.IsCancellationRequested&&!runtime.Stopping.IsCancellationRequested){}
            token.ThrowIfCancellationRequested();_lifetime.Token.ThrowIfCancellationRequested();runtime.Stopping.ThrowIfCancellationRequested();
            var items=results.Select((r,i)=>r??new LotusBatchItem(i,null,null,0,"deadline")).ToArray();
            return new(instance,items,items.Count(i=>i.Translation!=null&&i.Provider!="local"),items.Count(i=>i.Translation!=null&&i.Provider=="local"));
        }
        finally{batchGate.Release();}
    }
}
