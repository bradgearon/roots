using System.Net;
using System.Net.Sockets;
using System.Net.Security;
using System.Security.Authentication;
using System.Security.Cryptography.X509Certificates;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Wds.Roots.Host;
using Wds.Roots.Api.Binary;
using Wds.Roots.Tree;

static void Check(bool condition,string message){if(!condition)throw new Exception(message);}
using var cancellation=new CancellationTokenSource(TimeSpan.FromSeconds(15));
var ct=cancellation.Token;
using var a=ECDsa.Create(ECCurve.NamedCurves.nistP256);
using var b=ECDsa.Create(ECCurve.NamedCurves.nistP256);
using var third=ECDsa.Create(ECCurve.NamedCurves.nistP256);
string thirdId=DesktopRepChannel.Fingerprint(third);
long relayNow=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
byte[] relayBytes=PublicMeshFootprint.Sign(third,[new string('3',64)],relayNow,true);
var relayCard=PublicMeshFootprint.Verify(relayBytes,thirdId,relayNow);
string aid=DesktopRepChannel.Fingerprint(a),bid=DesktopRepChannel.Fingerprint(b);
Check(aid!=bid,"Separate identities");
byte[] publicArchive=new byte[2*1024*1024];new Random(42).NextBytes(publicArchive);
using var tlsKey=ECDsa.Create(ECCurve.NamedCurves.nistP256);
var certificateRequest=new CertificateRequest("CN=Roots Axon test",tlsKey,HashAlgorithmName.SHA256);
using var generated=certificateRequest.CreateSelfSigned(DateTimeOffset.UtcNow.AddDays(-1),DateTimeOffset.UtcNow.AddDays(1));
// Schannel may reject ephemeral CNG certificate keys. Match the existing
// Windows DesktopMeshIdentity PFX import; do not weaken TLS or identity checks.
using var cert=X509CertificateLoader.LoadPkcs12(generated.Export(X509ContentType.Pfx),null,
    OperatingSystem.IsWindows()?X509KeyStorageFlags.UserKeySet:X509KeyStorageFlags.EphemeralKeySet);
var listener=new TcpListener(IPAddress.Loopback,0);listener.Start();
try
{
    int port=((IPEndPoint)listener.LocalEndpoint).Port;
    var server=Task.Run(async ()=>{
        using var socket=await listener.AcceptTcpClientAsync(ct);
        using var tls=new SslStream(socket.GetStream(),false);
        await tls.AuthenticateAsServerAsync(new SslServerAuthenticationOptions{
            ServerCertificate=cert,EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13},ct);
        using var channel=await DesktopRepChannel.OpenOverTlsAsync(tls,b,false,aid,ct);
        Check(channel.PeerId==aid,"Authenticated client");
        var request=await channel.ReadAsync(ct);
        Check(request["op"]?.GetValue<string>()=="bind","Encrypted request");
        Check(request["binary_footprint_v1"]?.GetValue<bool>()==true,"Peer footprint opt in");
        await channel.SendAsync(new JsonObject{["op"]="bound",["root_graph"]=true,["binary_footprint_v1"]=true},ct);
        var card=await DesktopPublicFootprintExchange.ExchangeAsync(channel,b,[new string('1',64)],false,()=>{},ct);
        Check(card.Owner==aid&&card.Count==1&&Convert.ToHexString(card.Link(0)).ToLowerInvariant()==new string('2',64),"Production server received binary peer list");
        var forwarded=await DesktopPublicFootprintExchange.ExchangeDirectoryAsync(channel,[relayCard],false,()=>{},ct);
        Check(forwarded.Length==0,"No unsolicited relay from client");
        Check((await channel.ReadPublicBytesAsync(publicArchive.Length,DesktopKnowledgeArchive.MaxWire,ct)).SequenceEqual(publicArchive),"Large archive through TLS without additional payload encryption");
        await channel.SendAsync(new JsonObject{["op"]="archive_ack"},ct);
    },ct);
    try {
    using var client=new TcpClient();await client.ConnectAsync(IPAddress.Loopback,port,ct);
    using var tls=new SslStream(client.GetStream(),false,(_,presented,_,_)=>presented!=null&&presented.GetRawCertData().SequenceEqual(cert.RawData));
    await tls.AuthenticateAsClientAsync(new SslClientAuthenticationOptions{
        TargetHost="Roots Axon test",EnabledSslProtocols=SslProtocols.Tls12|SslProtocols.Tls13,
        CertificateRevocationCheckMode=X509RevocationMode.NoCheck},ct);
    using var channel=await DesktopRepChannel.OpenOverTlsAsync(tls,a,true,bid,ct);
    Check(channel.PeerId==bid,"Authenticated server");
    await channel.SendAsync(new JsonObject{["op"]="bind",["binary_footprint_v1"]=true},ct);
    var bound=await channel.ReadAsync(ct);
    Check(bound["op"]?.GetValue<string>()=="bound"&&bound["binary_footprint_v1"]?.GetValue<bool>()==true,"Encrypted reply");
    var card=await DesktopPublicFootprintExchange.ExchangeAsync(channel,a,[new string('2',64)],true,()=>{},ct);
    Check(card.Owner==bid&&card.Count==1&&Convert.ToHexString(card.Link(0)).ToLowerInvariant()==new string('1',64),"Production client received binary peer list");
    byte[] damaged=card.Bytes.ToArray();damaged[^1]^=1;
    try{PublicMeshFootprint.Verify(damaged,bid,DateTimeOffset.UtcNow.ToUnixTimeMilliseconds());throw new Exception("Tampered footprint accepted");}
    catch(CryptographicException){}
    var forwarded=await DesktopPublicFootprintExchange.ExchangeDirectoryAsync(channel,[card],true,()=>{},ct);
    Check(forwarded.Length==1&&forwarded[0].Owner==thirdId&&forwarded[0].RelayAllowed&&forwarded[0].Bytes.Span.SequenceEqual(relayBytes),"Actual TLS exact third-party relay; direct-only card excluded");
    await channel.SendPublicBytesAsync(publicArchive,DesktopKnowledgeArchive.MaxWire,ct);
    Check((await channel.ReadAsync(ct))["op"]?.GetValue<string>()=="archive_ack","TLS archive receipt");
    await server;
    } catch { if(server.IsCompleted)await server; throw; }
}
finally{listener.Stop();}
var graph=MeshGraphItem.Create("fragment","record.x.body","local:x:abc","en",1000,"Unlinked original");
using var doc=JsonDocument.Parse(JsonSerializer.Serialize(graph.Wire()));
var item=DesktopPublicItem.Parse(doc.RootElement);
var rows=item.Rows(aid,1001);
Check(item.Id==graph.Id&&rows.Any(r=>r.Source=="record.mesh.body"&&r.Body=="Unlinked original"),"Unlinked graph receipt");
Check(rows.All(r=>r.ExternalId.StartsWith("local:mesh:graph:")),"External key isolation");
Check(rows.Any(r=>r.Source=="record.mesh.external-peer"&&r.Body==aid),"Peer provenance");
var source=MeshGraphItem.Create("fragment","record.x.link","local:x:abc","",1000,"https://x.com/test/status/123");
using var linkDoc=JsonDocument.Parse(JsonSerializer.Serialize(source.Wire()));
Check(DesktopPublicItem.Parse(linkDoc.RootElement).Rows(aid,1001)[0].ExternalId==rows[0].ExternalId,"Original grouping");
Console.WriteLine("Public Axon protocol and Tree projection checks passed.");

Check(new DesktopArchiveProfile().Budget().Records==4096,"Initial 4096 record target");
Check(new DesktopArchiveProfile(InFlight:4096).Recover().Budget().Records==2048,"Interrupted archive reduces target");

var japanese=MeshGraphItem.Create("fragment","record.x.body","local:x:abc","ja",1000,"こんにちは。");
var binaryItem=DesktopPublicItem.Parse(JsonSerializer.SerializeToElement(japanese.Wire()));
var fixture=Convert.FromHexString("5242494e01000303010000008800000088000000010000008000000001000d000b00020012000000951967e11436834e2203eb075ca90513a6eecde0e1fe9a60b669e6610f557a899bfb5dba3ba59e02fe4731fd246e4edacc526721def7b24f7274fce66c28808de8030000000000007265636f72642e782e626f64796c6f63616c3a783a6162636a61e38193e38293e381abe381a1e381afe38082");
Check(DesktopBinaryKnowledge.Archive([DesktopBinaryKnowledge.Row(binaryItem)],1).SequenceEqual(fixture),"Independent UTF8 binary archive fixture");
var decoded=DesktopBinaryKnowledge.ReadArchive(fixture,[japanese.Id],1).Single();
Check(decoded.Graph==japanese,"Binary graph identity and provenance preserved");
var packed=DesktopKnowledgeArchive.PackBinary([binaryItem],65536,65536);
Check(DesktopKnowledgeArchive.Unpack(packed.Bytes,packed.Codec,packed.Sha,packed.RawSize,[japanese.Id],1,65536,65536,true)[0].Graph==japanese,
    "Production binary archive compression/digest round trip");
var manifest=new DesktopKnowledgeManifest([japanese.Id]);
Check(DesktopBinaryKnowledge.ReadManifest(DesktopBinaryKnowledge.Manifest(manifest)).SequenceEqual(Enumerable.Range(0,64).Select(manifest.Get)),
    "Binary partition roots unchanged");
var bucket=DesktopKnowledgeManifest.Bucket(japanese.Id);
var checkpoint=new DesktopKnowledgeManifest.Checkpoint(manifest.Get(bucket).Root,manifest.Get(bucket).Root,japanese.Id,false);
Check(DesktopBinaryKnowledge.ReadCheckpoints(DesktopBinaryKnowledge.Checkpoints(new Dictionary<int,DesktopKnowledgeManifest.Checkpoint>{{bucket,checkpoint}}))[bucket]==checkpoint,
    "Checkpoint resume cursor unchanged");
var bad=fixture.ToArray();bad[^1]^=1;
try{DesktopBinaryKnowledge.ReadArchive(bad,[japanese.Id],1);throw new Exception("Corrupt payload accepted");}
catch(Exception ex) when(ex is InvalidDataException or ArgumentException){}
Console.WriteLine("Binary archive, manifest and checkpoint checks passed.");

var footprintFixture=Convert.FromHexString("5242494e010006010100010013010000d30000000200020040420f0000000000e0fd1c000000000011086649cd3e5d1892200a4200b165bbea5c9f9b47ca83792d4f9a1ef0dc89215b000000111111111111111111111111111111111111111111111111111111111111111122222222222222222222222222222222222222222222222222222222222222223059301306072a8648ce3d020106082a8648ce3d030107034200048e533b6fa0bf7b4625bb30667c01fb607ef9f8b8a80fef5b300628703187b2a373eb1dbde03318366d069f83a6f5900053c73633cb041b21c55e1a86c1f400b448a3ac70983d4751f8d89fe277dd48e51c2c68b89a8bd4856c7d80e8f846b34960fdf7035c4d9a9bca6241e6a4c13f08ca517326acee42c08f1459222b46b6dd");
var fixtureCard=PublicMeshFootprint.Verify(footprintFixture,"11086649cd3e5d1892200a4200b165bbea5c9f9b47ca83792d4f9a1ef0dc8921",1000000);
Check(fixtureCard.Count==2&&fixtureCard.Link(0).SequenceEqual(Enumerable.Repeat((byte)0x11,32).ToArray())&&fixtureCard.Bytes.Span.SequenceEqual(footprintFixture),"Independent signed portable Java/.NET fixture");

var retainedRoot=Path.Combine(Path.GetTempPath(),"roots-receipt-"+Guid.NewGuid().ToString("N"));
Directory.CreateDirectory(retainedRoot);
try{
    var receipt=new DesktopPublicAxonReceipt(decoded,aid,1001,false);
    string path=Path.Combine(retainedRoot,"sample.pending.rbin.gz");
    DesktopBinaryReceipts.WriteArchive(path,[receipt]);
    var restored=DesktopBinaryReceipts.ReadArchive(path,false).Single();
    Check(!restored.Promoted&&restored.Peer==aid&&restored.At==1001&&restored.Parsed.Id==decoded.Id,"Recover pending durable receipt.");
    Check(DesktopBinaryKnowledge.Row(restored.Parsed).SequenceEqual(DesktopBinaryKnowledge.Row(decoded)),"Preserve exact knowledge row bytes.");
    File.Move(path,Path.Combine(retainedRoot,"sample.rbin.gz"));
    Check(DesktopBinaryReceipts.ReadArchive(Path.Combine(retainedRoot,"sample.rbin.gz"),true).Single().Promoted,"Committed receipt projection.");
    var damagedReceipt=DesktopBinaryReceipts.Encode(receipt);damagedReceipt[^1]^=1;
    try{DesktopBinaryReceipts.Decode(damagedReceipt,true);throw new Exception("Receipt tampering accepted");}
    catch(InvalidDataException){}
    var oldReceipt=JsonSerializer.Deserialize<DesktopPublicAxonReceipt>(JsonSerializer.Serialize(receipt),DesktopPublicAxonReceipt.Options);
    Check(oldReceipt?.Parsed.Id==receipt.Parsed.Id,"Legacy JSON receipt can still be read.");
    Console.WriteLine("Durable binary knowledge receipt and recovery checks passed.");
}finally{Directory.Delete(retainedRoot,true);}
