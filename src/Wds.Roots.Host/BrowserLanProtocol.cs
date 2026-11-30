using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Buffers.Binary;

namespace Wds.Roots.Host;

internal static class BrowserLanProtocol
{
    public const int DiscoveryPort = 8225, TransportPort = 8226;
    public static bool Hex(string? s) => s is { Length: 64 } && s.All(Uri.IsHexDigit);
    public static bool Equal(string? a, string? b) => Hex(a) && Hex(b) &&
        CryptographicOperations.FixedTimeEquals(Convert.FromHexString(a!), Convert.FromHexString(b!));
    public static string Pin(X509Certificate2 cert) => Convert.ToHexString(SHA256.HashData(cert.RawData)).ToLowerInvariant();
    static string Mac(string key, string value) => Convert.ToHexString(
        HMACSHA256.HashData(Convert.FromHexString(key), Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
    public static string HostName(string key) => "roots-" + Mac(key, "roots.browser.name.v2")[..32] + ".local";
    public static string QueryProof(string key, string nonce) => Mac(key, "roots.browser.query.v2\n" + nonce);
    public static string Transcript(string nonce, string pin, string tls, string name, bool tree, string address) =>
        "roots.browser.host.v2\n" + nonce + "\n" + pin + "\n" + tls + "\n" + name + "\n" + (tree ? "1" : "0") + "\n" + address;
    public static string HostProof(string key, string transcript) => Mac(key, transcript);
    public static IPAddress Normalize(IPAddress ip) => ip.IsIPv4MappedToIPv6 ? ip.MapToIPv4() : ip;
    public static bool Private(IPAddress ip)
    {
        var b = Normalize(ip).GetAddressBytes();
        return b.Length == 4 && (b[0] == 10 || b[0] == 172 && b[1] is >= 16 and <= 31 || b[0] == 192 && b[1] == 168);
    }
    static uint Number(IPAddress ip) => BinaryPrimitives.ReadUInt32BigEndian(ip.GetAddressBytes());
    internal static IEnumerable<(IPAddress Ip, int Prefix)> Interfaces()
    {
        foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
        {
            if (nic.OperationalStatus != OperationalStatus.Up || nic.NetworkInterfaceType is NetworkInterfaceType.Loopback or NetworkInterfaceType.Tunnel) continue;
            foreach (var a in nic.GetIPProperties().UnicastAddresses)
                if (a.Address.AddressFamily == AddressFamily.InterNetwork && Private(a.Address) && a.PrefixLength is >= 8 and <= 30)
                    yield return (a.Address, a.PrefixLength);
        }
    }
    internal static bool OnLink(IPAddress remote, IPAddress local, int prefix)
    {
        remote = Normalize(remote); local = Normalize(local);
        if (!Private(remote) || !Private(local) || prefix is < 8 or > 30) return false;
        uint r = Number(remote), a = Number(local), mask = uint.MaxValue << (32 - prefix);
        return r != a && (r & mask) == (a & mask) && r != (a & mask) && r != ((a & mask) | ~mask);
    }
    public static bool OnLink(IPAddress remote, IPAddress local) =>
        Interfaces().Any(a => a.Ip.Equals(Normalize(local)) && OnLink(remote, a.Ip, a.Prefix));
    public static IPAddress? InterfaceFor(IPAddress remote) =>
        Interfaces().Where(a => OnLink(remote, a.Ip, a.Prefix)).OrderByDescending(a=>a.Prefix).Select(a=>a.Ip).FirstOrDefault();
}
