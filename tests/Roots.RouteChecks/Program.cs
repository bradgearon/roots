using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using Wds.Roots.Api.Binary;
static void Check(bool ok,string why){if(!ok)throw new Exception(why);}
static void Deny(Action a){try{a();}catch(Exception e) when(e is ArgumentException or InvalidDataException or CryptographicException){return;}throw new Exception("Invalid route accepted");}
using var rsa=RSA.Create(3072);
var request=new CertificateRequest("CN=Roots Route Fixture",rsa,HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1);
using var cert=request.CreateSelfSigned(DateTimeOffset.UtcNow.AddDays(-1),DateTimeOffset.UtcNow.AddDays(1));
string token=new('a',64),pin=Convert.ToHexString(SHA256.HashData(cert.RawData)).ToLowerInvariant(),endpoint=new('b',64);
long now=DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
var signed=TranslationRouteRecord.Sign(token,cert,endpoint,"https://relay.example.org/",now);
var route=TranslationRouteRecord.Verify(signed,token,pin,now);
Check(route.Endpoint==endpoint&&route.Relay=="https://relay.example.org/"&&route.Expires==now+300000,"Exact pinned route");
Deny(()=>TranslationRouteRecord.Verify(signed,new string('c',64),pin,now));
Deny(()=>TranslationRouteRecord.Verify(signed,token,new string('c',64),now));
Deny(()=>TranslationRouteRecord.Verify(signed,token,pin,now+300000));
Deny(()=>TranslationRouteRecord.Sign(token,cert,endpoint,"http://relay.example.org/",now));
var tampered=signed.ToArray();tampered[^1]^=1;Deny(()=>TranslationRouteRecord.Verify(tampered,token,pin,now));
if(args.Length==1){
    Directory.CreateDirectory(args[0]);
    File.WriteAllBytes(Path.Combine(args[0],"route.rbin"),signed);
    File.WriteAllText(Path.Combine(args[0],"pairing.txt"),token+":"+pin);
}
string root=Path.Combine(Path.GetTempPath(),"roots-pair-check-"+Guid.NewGuid().ToString("N"));
try{
    var grants=new Wds.Roots.Host.Runtime.TranslationDeviceBinding(root);
    string id=new('d',64);
    Check(!grants.Allowed(id,false),"Remote connection cannot auto enroll");
    Check(grants.Allowed(id,true)&&grants.Allowed(id,false),"Authenticated LAN enrollment persists");
    string dir=Path.Combine(root,"intelligence","internal-mesh","translation-devices");
    Check(!File.Exists(Path.Combine(Path.GetDirectoryName(dir)!,"allowed-devices.txt")),"No intelligence transport grant created");
    File.WriteAllBytes(Path.Combine(dir,id+".deny"),[1]);
    Check(!grants.Allowed(id,true)&&!grants.Allowed(id,false),"Revocation wins over reconnection");
    Check(!grants.Allowed("../invalid",true),"Invalid endpoint denied");
}finally{if(Directory.Exists(root))Directory.Delete(root,true);}
Console.WriteLine("Certificate-pinned route, expiry, tampering, automatic scoped binding and revocation checks passed.");
