using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Buffers.Binary;

namespace Wds.Roots.Host;

// Shared with the native browser bridge. Discovery proves possession of the
// existing key without sending it. The proof binds the actual TLS certificate.
internal static class BrowserLanProtocol
{
    public const int Port = 8223;
    public static bool Hex(string? s) => s is { Length: 64 } && s.All(Uri.IsHexDigit);
    public static bool Equal(string? a, string? b) => Hex(a) && Hex(b) &&
        CryptographicOperations.FixedTimeEquals(Convert.FromHexString(a!), Convert.FromHexString(b!));
    public static string Nonce() => Convert.ToHexString(RandomNumberGenerator.GetBytes(32)).ToLowerInvariant();
    public static string Pin(X509Certificate cert) => cert.GetCertHashString(HashAlgorithmName.SHA256).ToLowerInvariant();
    static string Mac(string key, string value) => Convert.ToHexString(
        HMACSHA256.HashData(Convert.FromHexString(key), Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
    public static string QueryProof(string key, string nonce) => Mac(key, "roots.browser.query.v1\n" + nonce);
    public static string HostProof(string key, string nonce, string pin, string name, bool tree) =>
        Mac(key, "roots.browser.host.v1\n" + nonce + "\n" + pin + "\n" + name + "\n" + (tree ? "1" : "0"));
    public static IPAddress Normalize(IPAddress ip) => ip.IsIPv4MappedToIPv6 ? ip.MapToIPv4() : ip;
    public static bool Private(IPAddress ip)
    {
        var bytes = Normalize(ip).GetAddressBytes();
        return bytes.Length == 4 && (bytes[0] == 10 || bytes[0] == 172 && bytes[1] is >= 16 and <= 31 ||
            bytes[0] == 192 && bytes[1] == 168);
    }
    static uint Number(IPAddress ip) => BinaryPrimitives.ReadUInt32BigEndian(ip.GetAddressBytes());
    static IPAddress Address(uint n)
    {
        byte[] b = new byte[4]; BinaryPrimitives.WriteUInt32BigEndian(b, n); return new IPAddress(b);
    }
    static uint Mask(int prefix) => uint.MaxValue << (32 - prefix);
    static IEnumerable<(IPAddress Ip, int Prefix)> Interfaces()
    {
        foreach (var nic in NetworkInterface.GetAllNetworkInterfaces()
            .OrderByDescending(nic => nic.GetIPProperties().GatewayAddresses.Count > 0))
        {
            if (nic.OperationalStatus != OperationalStatus.Up || nic.NetworkInterfaceType is NetworkInterfaceType.Loopback or NetworkInterfaceType.Tunnel) continue;
            foreach (var a in nic.GetIPProperties().UnicastAddresses)
                if (a.Address.AddressFamily == AddressFamily.InterNetwork && Private(a.Address) && a.PrefixLength is >= 8 and <= 30)
                    yield return (a.Address, a.PrefixLength);
        }
    }
    public static bool OnLink(IPAddress ip, IPAddress? local = null)
    {
        ip = Normalize(ip);
        if (!Private(ip)) return false;
        uint remote = Number(ip);
        return Interfaces().Any(a => (local == null || a.Ip.Equals(Normalize(local))) &&
            !a.Ip.Equals(ip) && (remote & Mask(a.Prefix)) == (Number(a.Ip) & Mask(a.Prefix)) &&
            remote != (Number(a.Ip) & Mask(a.Prefix)) && remote != ((Number(a.Ip) & Mask(a.Prefix)) | ~Mask(a.Prefix)));
    }
    // Bounded, private on-link IPv4 only. Probe the local /24 first, then up to
    // a /22 on larger interfaces. Never enumerate the Internet or a routed subnet.
    public static IEnumerable<IPAddress> Candidates()
    {
        var seen = new HashSet<IPAddress>();
        foreach (var a in Interfaces().Take(4))
        {
            uint own = Number(a.Ip), network = own & Mask(a.Prefix), broadcast = network | ~Mask(a.Prefix);
            foreach (int prefix in new[] { Math.Max(24, a.Prefix), Math.Max(22, a.Prefix) }.Distinct())
            {
                uint start = own & Mask(prefix), end = start | ~Mask(prefix);
                for (uint n = start; n <= end; n++)
                {
                    var ip = Address(n);
                    if (n != own && n > network && n < broadcast && seen.Add(ip)) yield return ip;
                }
            }
        }
    }
}
