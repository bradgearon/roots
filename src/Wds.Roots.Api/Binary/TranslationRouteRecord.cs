// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;

namespace Wds.Roots.Api.Binary;

// The existing pairing key identifies a private lookup slot on the existing
// Kademlia network. A DHT router is not a trusted identity or compute grant.
// The actual desktop compute certificate signs the Iroh locator binding.
public sealed record TranslationRouteRecord(string Endpoint,string Relay,long Issued,long Expires)
{
    public const ushort DescriptorType=0x0109,EnvelopeType=0x010a;
    public const int MaxBytes=8192;
    public const long LifetimeMs=300_000;
    public static byte[] Locator(string token,string pin)
    {
        if(token.Length!=64||pin.Length!=64)throw new ArgumentException("Invalid pairing key.");
        byte[] secret=Convert.FromHexString(token);
        try{
            using var h=IncrementalHash.CreateHMAC(HashAlgorithmName.SHA256,secret);
            h.AppendData("roots.translation.route.v1\0"u8);h.AppendData(Convert.FromHexString(pin));
            return h.GetHashAndReset();
        }finally{CryptographicOperations.ZeroMemory(secret);}
    }
    static bool RelayValid(string text)=>text.Length is >=9 and <=512&&text.All(c=>c is >=(char)33 and <=(char)126)&&
        Uri.TryCreate(text,UriKind.Absolute,out var uri)&&uri.Scheme=="https"&&uri.Host.Length>0&&
        uri.UserInfo==""&&uri.Query==""&&uri.Fragment==""&&uri.AbsolutePath=="/";
    static bool Printable(ReadOnlySpan<byte> bytes){foreach(byte b in bytes)if(b<33||b>126)return false;return true;}
    static bool EndpointValid(string text)=>text.Length==64&&text.All(c=>c is >= '0' and <= '9' or >= 'a' and <= 'f');
    public static byte[] Sign(string token,X509Certificate2 certificate,string endpoint,string relay,long now)
    {
        if(!EndpointValid(endpoint)||!RelayValid(relay)||now<0||now>long.MaxValue-LifetimeMs)
            throw new ArgumentException("Invalid translation route.");
        var locator=Locator(token,Convert.ToHexString(certificate.GetCertHash(HashAlgorithmName.SHA256)));
        byte[] url=Encoding.ASCII.GetBytes(relay);
        var inner=RootsBinaryFrame.Allocate(DescriptorType,84+url.Length);var c=inner.AsSpan(20);
        locator.CopyTo(c);Convert.FromHexString(endpoint).CopyTo(c[32..]);
        BinaryPrimitives.WriteInt64LittleEndian(c[64..],now);
        BinaryPrimitives.WriteInt64LittleEndian(c[72..],now+LifetimeMs);
        BinaryPrimitives.WriteUInt16LittleEndian(c[80..],(ushort)url.Length);url.CopyTo(c[84..]);
        using var rsa=certificate.GetRSAPrivateKey()??throw new CryptographicException("Missing compute identity key.");
        byte[] sig=rsa.SignData(inner,HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1),cert=certificate.RawData;
        if(sig.Length is <256 or >512||cert.Length is <1 or >4096)throw new InvalidDataException("Route certificate bounds.");
        var frame=RootsBinaryFrame.Allocate(EnvelopeType,40+inner.Length+cert.Length+sig.Length);
        var b=frame.AsSpan(20);locator.CopyTo(b);
        BinaryPrimitives.WriteUInt32LittleEndian(b[32..],(uint)inner.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(b[36..],(ushort)cert.Length);
        BinaryPrimitives.WriteUInt16LittleEndian(b[38..],(ushort)sig.Length);
        inner.CopyTo(b[40..]);cert.CopyTo(b[(40+inner.Length)..]);sig.CopyTo(b[(40+inner.Length+cert.Length)..]);
        if(frame.Length>MaxBytes)throw new InvalidDataException("Route frame too large.");
        return frame;
    }
    public static TranslationRouteRecord Verify(ReadOnlySpan<byte> frame,string token,string pin,long now)
    {
        if(frame.Length>MaxBytes)throw new InvalidDataException("Route frame limit.");
        var view=RootsBinaryFrame.Read(frame,EnvelopeType);var b=view.Core;
        byte[] locator=Locator(token,pin);
        if(b.Length<40||!view.Extensions.IsEmpty||!b[..32].SequenceEqual(locator))throw new InvalidDataException("Route lookup mismatch.");
        uint n=BinaryPrimitives.ReadUInt32LittleEndian(b[32..]);
        int k=BinaryPrimitives.ReadUInt16LittleEndian(b[36..]),s=BinaryPrimitives.ReadUInt16LittleEndian(b[38..]);
        if(n is <113 or >616||k is <1 or >4096||s is <256 or >512||b.Length!=40+(long)n+k+s)
            throw new InvalidDataException("Route envelope bounds.");
        var inner=b.Slice(40,(int)n);var certBytes=b.Slice(40+(int)n,k);
        if(!CryptographicOperations.FixedTimeEquals(SHA256.HashData(certBytes),Convert.FromHexString(pin)))
            throw new CryptographicException("Route desktop certificate mismatch.");
        using var cert=X509CertificateLoader.LoadCertificate(certBytes);
        var at=DateTimeOffset.FromUnixTimeMilliseconds(now).UtcDateTime;
        if(at<cert.NotBefore.ToUniversalTime()||at>=cert.NotAfter.ToUniversalTime())throw new CryptographicException("Expired route certificate.");
        using var rsa=cert.GetRSAPublicKey()??throw new CryptographicException("Missing route public key.");
        if(!rsa.VerifyData(inner,b[(40+(int)n+k)..],HashAlgorithmName.SHA256,RSASignaturePadding.Pkcs1))
            throw new CryptographicException("Route signature mismatch.");
        var descriptor=RootsBinaryFrame.Read(inner,DescriptorType);var c=descriptor.Core;
        if(c.Length<84||!descriptor.Extensions.IsEmpty||!c[..32].SequenceEqual(locator)||BinaryPrimitives.ReadUInt16LittleEndian(c[82..])!=0)
            throw new InvalidDataException("Route descriptor.");
        int length=BinaryPrimitives.ReadUInt16LittleEndian(c[80..]);
        long issued=BinaryPrimitives.ReadInt64LittleEndian(c[64..]),expires=BinaryPrimitives.ReadInt64LittleEndian(c[72..]);
        if(length is <9 or >512||c.Length!=84+length||issued<0||issued>now+5000||expires<=now||expires<=issued||expires-issued>LifetimeMs||
            !Printable(c[84..]))throw new InvalidDataException("Route time or URL.");
        string relay=Encoding.ASCII.GetString(c[84..]);if(!RelayValid(relay))throw new InvalidDataException("Route relay URL.");
        return new(Convert.ToHexString(c.Slice(32,32)).ToLowerInvariant(),relay,issued,expires);
    }
}
