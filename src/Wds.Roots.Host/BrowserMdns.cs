using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Text;

namespace Wds.Roots.Host;

// Only answers A queries for this key-derived name. No credentials or content
// are advertised. Authentication happens independently at the discovery endpoint.
internal sealed class BrowserMdns : IAsyncDisposable
{
    static readonly IPAddress Group = IPAddress.Parse("224.0.0.251");
    readonly string _name;
    readonly UdpClient _udp = new(AddressFamily.InterNetwork);
    readonly CancellationTokenSource _stop = new();
    Task? _task;
    readonly HashSet<IPAddress> _joined = new();
    readonly Dictionary<IPAddress,long> _announced = new();
    public BrowserMdns(string name)
    {
        _name = name;
        try
        {
            _udp.Client.ExclusiveAddressUse = false;
            _udp.Client.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
            _udp.Client.Bind(new IPEndPoint(IPAddress.Any,5353));
            _udp.Ttl = 255;
            _udp.Client.SetSocketOption(SocketOptionLevel.IP, SocketOptionName.MulticastTimeToLive, 255);
            _task = Run();
        }
        catch { _udp.Dispose(); _stop.Dispose(); throw; }
    }
    void Join()
    {
        var current = BrowserLanProtocol.Interfaces().Select(a=>a.Ip).Distinct().ToHashSet();
        foreach(var ip in _joined.Where(ip=>!current.Contains(ip)).ToArray())
        {
            try { _udp.Client.SetSocketOption(SocketOptionLevel.IP, SocketOptionName.DropMembership, new MulticastOption(Group,ip)); } catch(SocketException) {}
            _joined.Remove(ip);_announced.Remove(ip);
        }
        foreach(var ip in current.Where(ip=>!_joined.Contains(ip)))
        {
            try { _udp.JoinMulticastGroup(Group,ip); _joined.Add(ip); } catch(SocketException) {}
        }
    }
    async Task Run()
    {
        while(!_stop.IsCancellationRequested)
        {
            try
            {
                Join();
                long now=Environment.TickCount64;
                foreach(var interfaceIp in _joined.ToArray()){
                    if(_announced.TryGetValue(interfaceIp,out long last)&&now-last<60_000)continue;
                    try{
                        _udp.Client.SetSocketOption(SocketOptionLevel.IP,SocketOptionName.MulticastInterface,interfaceIp.GetAddressBytes());
                        await _udp.SendAsync(Announcement(_name,interfaceIp),new IPEndPoint(Group,5353),_stop.Token);
                        _announced[interfaceIp]=now;
                    }catch(SocketException){}
                }
                using var tick = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
                tick.CancelAfter(3000);
                var request = await _udp.ReceiveAsync(tick.Token);
                var ip = BrowserLanProtocol.InterfaceFor(request.RemoteEndPoint.Address);
                if(ip==null||!TryAnswer(request.Buffer,_name,ip,request.RemoteEndPoint.Port!=5353,out var answer,out var unicast)) continue;
                if(unicast) await _udp.SendAsync(answer,request.RemoteEndPoint,_stop.Token);
                else
                {
                    _udp.Client.SetSocketOption(SocketOptionLevel.IP,SocketOptionName.MulticastInterface,ip.GetAddressBytes());
                    await _udp.SendAsync(answer,new IPEndPoint(Group,5353),_stop.Token);
                }
            }
            catch(OperationCanceledException) when(!_stop.IsCancellationRequested) {}
            catch(SocketException) when(!_stop.IsCancellationRequested) { await Task.Delay(500,_stop.Token); }
            catch(OperationCanceledException) { break; }
        }
    }
    static ushort U16(byte[] b,int at)=>BinaryPrimitives.ReadUInt16BigEndian(b.AsSpan(at,2));
    static void U16(Stream s,int n){s.WriteByte((byte)(n>>8));s.WriteByte((byte)n);}
    static void Name(Stream s,string name)
    {
        foreach(var label in name.Split('.')){var b=Encoding.ASCII.GetBytes(label);s.WriteByte((byte)b.Length);s.Write(b);}
        s.WriteByte(0);
    }
    static bool ReadName(byte[] b,ref int p,out string name)
    {
        var labels=new List<string>();int i=p,hops=0;bool jumped=false;
        while(i<b.Length&&hops++<64)
        {
            int n=b[i++];
            if(n==0){if(!jumped)p=i;name=string.Join(".",labels);return name.Length<=253;}
            if((n&0xc0)==0xc0){if(i>=b.Length)break;int target=((n&63)<<8)|b[i++];if(!jumped)p=i;jumped=true;if(target>=i-2)break;i=target;continue;}
            if(n>63||i+n>b.Length)break;
            labels.Add(Encoding.ASCII.GetString(b,i,n));i+=n;
        }
        name="";return false;
    }
    internal static bool TryAnswer(byte[] query,string expected,IPAddress ip,bool legacy,out byte[] answer,out bool unicast)
    {
        answer=[];unicast=legacy;
        if(query.Length is <12 or >9000||(U16(query,2)&0xf800)!=0||U16(query,4) is 0 or >32)return false;
        int p=12;bool match=false;
        for(int q=0;q<U16(query,4);q++)
        {
            if(!ReadName(query,ref p,out var name)||p+4>query.Length)return false;
            int type=U16(query,p),cls=U16(query,p+2);p+=4;
            if(name.Equals(expected,StringComparison.OrdinalIgnoreCase)&&type is 1 or 255&&(cls&0x7fff)==1){match=true;unicast|=(cls&0x8000)!=0;}
        }
        if(!match)return false;
        using var ms=new MemoryStream();
        U16(ms,legacy?U16(query,0):0);U16(ms,0x8400);U16(ms,legacy?1:0);U16(ms,1);U16(ms,0);U16(ms,0);
        if(legacy){Name(ms,expected);U16(ms,1);U16(ms,1);}
        Name(ms,expected);U16(ms,1);U16(ms,legacy?1:0x8001);U16(ms,0);U16(ms,legacy?10:120);U16(ms,4);ms.Write(ip.GetAddressBytes());
        answer=ms.ToArray();return true;
    }
    internal static byte[] Announcement(string name,IPAddress ip)
    {
        using var ms=new MemoryStream();
        U16(ms,0);U16(ms,0x8400);U16(ms,0);U16(ms,1);U16(ms,0);U16(ms,0);
        Name(ms,name);U16(ms,1);U16(ms,0x8001);U16(ms,0);U16(ms,120);U16(ms,4);ms.Write(ip.GetAddressBytes());
        return ms.ToArray();
    }
    public async ValueTask DisposeAsync()
    {
        _stop.Cancel();_udp.Dispose();
        if(_task!=null)try{await _task;}catch(OperationCanceledException){}catch(ObjectDisposedException){}
        _stop.Dispose();
    }
}
