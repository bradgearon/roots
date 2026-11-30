using System.Buffers.Binary;
using System.Collections.Concurrent;
using System.Net;
using System.Net.WebSockets;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Text.Json;
using Wds.Roots.Host;

// Chrome native messaging uses length-prefixed UTF-8 JSON on stdin/stdout.
// No listener or local model is started on the Surface.
internal static class Program
{
    static readonly Stream Input = Console.OpenStandardInput();
    static readonly Stream Output = Console.OpenStandardOutput();
    static readonly SemaphoreSlim OutputGate = new(1);
    static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web);
    const int InputLimit = 256 * 1024, OutputLimit = 900 * 1024;
    record Route(IPAddress Ip, string Pin, string Name, bool TreeAvailable)
    {
        public string Base => $"https://{Ip}:{BrowserLanProtocol.Port}";
    }
    static string? Str(JsonElement e, string name) =>
        e.ValueKind == JsonValueKind.Object && e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() : null;
    static bool Bool(JsonElement e, string name) => e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.True;
    static bool Current(X509Certificate cert) =>
        cert is X509Certificate2 c && c.NotBefore.ToUniversalTime() <= DateTime.UtcNow && c.NotAfter.ToUniversalTime() > DateTime.UtcNow;

    static async Task<JsonDocument?> Read(CancellationToken ct)
    {
        byte[] header = new byte[4];
        if (await Input.ReadAsync(header.AsMemory(0, 1), ct) == 0) return null;
        await Input.ReadExactlyAsync(header.AsMemory(1), ct);
        int length = BinaryPrimitives.ReadInt32LittleEndian(header);
        if (length <= 0 || length > InputLimit) throw new InvalidDataException("native_frame_size");
        byte[] bytes = new byte[length];
        await Input.ReadExactlyAsync(bytes, ct);
        return JsonDocument.Parse(bytes);
    }
    static async Task Write(object value, CancellationToken ct)
    {
        byte[] data = JsonSerializer.SerializeToUtf8Bytes(value, Json);
        if (data.Length > OutputLimit) throw new InvalidDataException("native_response_size");
        byte[] header = new byte[4]; BinaryPrimitives.WriteInt32LittleEndian(header, data.Length);
        await OutputGate.WaitAsync(ct);
        try { await Output.WriteAsync(header, ct); await Output.WriteAsync(data, ct); await Output.FlushAsync(ct); }
        finally { OutputGate.Release(); }
    }
    static HttpClient Http(Func<X509Certificate2, bool> verify)
    {
        var handler = new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false,
            ServerCertificateCustomValidationCallback = (_, cert, _, _) => cert != null && verify(cert) };
        return new HttpClient(handler) { Timeout = Timeout.InfiniteTimeSpan, MaxResponseContentBufferSize = OutputLimit };
    }
    static bool Pinned(X509Certificate cert, string pin) => Current(cert) && BrowserLanProtocol.Equal(pin, BrowserLanProtocol.Pin(cert));

    static async Task<Route?> Probe(IPAddress ip, string token, string? requiredPin, CancellationToken ct)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
        timeout.CancelAfter(TimeSpan.FromMilliseconds(850));
        string nonce = BrowserLanProtocol.Nonce();
        string? tlsPin = null;
        // This connection carries ONLY a fresh nonce and a domain-separated
        // HMAC challenge, never the access token or user data. Reject unless
        // the reply proves the same key AND binds the actual presented cert.
        using var client = Http(cert =>
        {
            if (!Current(cert)) return false;
            tlsPin = BrowserLanProtocol.Pin(cert);
            return requiredPin == null || BrowserLanProtocol.Equal(tlsPin, requiredPin);
        });
        try
        {
            string proof = BrowserLanProtocol.QueryProof(token, nonce);
            using var response = await client.GetAsync($"https://{ip}:{BrowserLanProtocol.Port}/api/translation/v1/discover?nonce={nonce}&proof={proof}", timeout.Token);
            if (!response.IsSuccessStatusCode || tlsPin == null) return null;
            using var doc = JsonDocument.Parse(await response.Content.ReadAsByteArrayAsync(timeout.Token));
            var e = doc.RootElement;
            string? name = Str(e, "name"), pin = Str(e, "pin");
            bool tree = Bool(e, "treeAvailable");
            if (name is not { Length: > 0 and <= 253 } || name.Contains('\n') || name.Contains('\r') ||
                !BrowserLanProtocol.Equal(tlsPin, pin) || !BrowserLanProtocol.Equal(Str(e, "proof"),
                    BrowserLanProtocol.HostProof(token, nonce, tlsPin, name, tree))) return null;
            return new Route(ip, tlsPin, name, tree);
        }
        catch (Exception e) when (e is HttpRequestException or OperationCanceledException or JsonException or InvalidOperationException or IOException) { return null; }
    }
    static async Task<Route> Find(string token, string? pin, string? previousAddress, CancellationToken ct)
    {
        if (pin != null && IPAddress.TryParse(previousAddress, out var cached) && BrowserLanProtocol.OnLink(cached))
        {
            var known = await Probe(cached, token, pin, ct);
            if (known != null) return known;
        }
        var found = new ConcurrentDictionary<string, Route>(StringComparer.OrdinalIgnoreCase);
        // Prefer the local /24 for a quick first connection. Broaden only if no
        // matching host was found. A pinned identity may reconnect immediately.
        var candidates = BrowserLanProtocol.Candidates().Take(4096).ToArray();
        foreach (var group in candidates.Chunk(256))
        {
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct);
            try
            {
                await Parallel.ForEachAsync(group, new ParallelOptions { MaxDegreeOfParallelism = 64, CancellationToken = stop.Token },
                    async (ip, cancel) =>
                    {
                        var route = await Probe(ip, token, pin, cancel);
                        if (route == null) return;
                        found.TryAdd(route.Pin, route);
                        if (pin != null) stop.Cancel();
                    });
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested && stop.IsCancellationRequested) { }
            if (found.Count > 1) throw new InvalidOperationException("multiple_matching_hosts");
            if (found.Count == 1) return found.Values.Single();
        }
        ct.ThrowIfCancellationRequested();
        throw new InvalidOperationException("roots_host_not_found");
    }

    static async Task<JsonDocument?> Receive(ClientWebSocket socket, CancellationToken ct)
    {
        using var buffer = new MemoryStream();
        byte[] part = new byte[8192];
        while (true)
        {
            var r = await socket.ReceiveAsync(new ArraySegment<byte>(part), ct);
            if (r.MessageType == WebSocketMessageType.Close) return null;
            if (r.MessageType != WebSocketMessageType.Text || buffer.Length + r.Count > 64 * 1024) throw new InvalidDataException("socket_frame_size");
            buffer.Write(part, 0, r.Count);
            if (r.EndOfMessage) return JsonDocument.Parse(buffer.ToArray());
        }
    }
    static async Task Relay(ClientWebSocket socket, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            using var response = await Receive(socket, ct);
            if (response == null) return;
            await Write(response.RootElement, ct);
        }
    }

    static async Task Tree(HttpClient http, Route route, string token, JsonElement request, CancellationToken ct)
    {
        string id = Str(request, "id") ?? "";
        if (id.Length is 0 or > 80) return;
        try
        {
            string path = Str(request, "path") ?? "";
            string method = Str(request, "method") ?? "";
            if (!route.TreeAvailable) { await Write(new { type = "treeResult", id, result = new { ok = false, error = "tree_lan_disabled" } }, ct); return; }
            if (path.Length is 0 or > 8192 || !path.StartsWith('/') || path.StartsWith("//") ||
                path.Contains('\\') || path.Contains('#') || method is not ("GET" or "POST"))
                throw new InvalidDataException("invalid_tree_route");
            var uri = new Uri(route.Base + "/api/tree/v1" + path);
            if (uri.Scheme != "https" || uri.Host != route.Ip.ToString() || uri.Port != BrowserLanProtocol.Port ||
                !uri.AbsolutePath.StartsWith("/api/tree/v1/", StringComparison.Ordinal))
                throw new InvalidDataException("invalid_tree_route");
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
            int ms = request.TryGetProperty("timeout", out var t) && t.TryGetInt32(out int n) ? Math.Clamp(n, 1000, 120000) : 10000;
            timeout.CancelAfter(ms);
            using var message = new HttpRequestMessage(new HttpMethod(method), uri);
            message.Headers.Add("X-SixStars-Token", token);
            if (method == "POST" && request.TryGetProperty("body", out var body))
                message.Content = new StringContent(body.GetRawText(), Encoding.UTF8, "application/json");
            using var response = await http.SendAsync(message, timeout.Token);
            byte[] bytes = await response.Content.ReadAsByteArrayAsync(timeout.Token);
            using var doc = JsonDocument.Parse(bytes);
            var result = doc.RootElement;
            await Write(new { type = "treeResult", id, httpOk = response.IsSuccessStatusCode, result }, ct);
        }
        catch (Exception) when (!ct.IsCancellationRequested)
        {
            await Write(new { type = "treeResult", id, result = new { ok = false, error = "tree_service_unavailable" } }, ct);
        }
    }

    public static async Task<int> Main()
    {
        using var life = new CancellationTokenSource();
        bool connected = false;
        try
        {
            using var first = await Read(life.Token);
            if (first == null) return 0;
            var hello = first.RootElement;
            string? token = Str(hello, "token"), pin = Str(hello, "pin");
            if (Str(hello, "type") != "auth" || !BrowserLanProtocol.Hex(token) ||
                (pin != null && !BrowserLanProtocol.Hex(pin))) throw new InvalidOperationException("invalid_key");
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(life.Token);
            deadline.CancelAfter(TimeSpan.FromSeconds(35));
            var route = await Find(token!, pin, Str(hello, "address"), deadline.Token);
            using var socket = new ClientWebSocket();
            socket.Options.Proxy = null;
            socket.Options.SetRequestHeader("X-SixStars-Token", token!);
            socket.Options.RemoteCertificateValidationCallback = (_, cert, _, _) => cert != null && Pinned(cert, route.Pin);
            await socket.ConnectAsync(new Uri($"wss://{route.Ip}:{BrowserLanProtocol.Port}/api/translation/v1/socket"), deadline.Token);
            using var auth = await Receive(socket, deadline.Token);
            if (auth == null || Str(auth.RootElement, "type") != "auth" || !Bool(auth.RootElement, "ok"))
                throw new InvalidOperationException("roots_auth_rejected");
            connected = true;
            await Write(new { type = "auth", ok = true, transport = "lan-websocket",
                host = route.Name, address = route.Ip.ToString(), pin = route.Pin, treeAvailable = route.TreeAvailable }, life.Token);
            using var http = Http(cert => Pinned(cert, route.Pin));
            using var treeSlots = new SemaphoreSlim(8);
            var treeTasks = new List<Task>();
            async Task ReadLoop()
            {
                while (!life.IsCancellationRequested)
                {
                    using var doc = await Read(life.Token);
                    if (doc == null) return;
                    var frame = doc.RootElement;
                    string? type = Str(frame, "type");
                    if (type == "tree")
                    {
                        treeTasks.RemoveAll(task => task.IsCompleted);
                        if (!treeSlots.Wait(0))
                        {
                            await Write(new { type = "treeResult", id = Str(frame, "id"), result = new { ok = false, error = "tree_busy" } }, life.Token);
                            continue;
                        }
                        var clone = frame.Clone();
                        treeTasks.Add(Task.Run(async () =>
                        {
                            try { await Tree(http, route, token!, clone, life.Token); }
                            finally { treeSlots.Release(); }
                        }));
                    }
                    else if (type is "translate" or "detect" or "cancel" or "ping")
                    {
                        byte[] data = Encoding.UTF8.GetBytes(frame.GetRawText());
                        if (data.Length <= 64 * 1024)
                            await socket.SendAsync(new ArraySegment<byte>(data), WebSocketMessageType.Text, true, life.Token);
                    }
                }
            }
            Task read = ReadLoop(), relay = Relay(socket, life.Token);
            await Task.WhenAny(read, relay);
            await life.CancelAsync();
            socket.Abort();
            try { await Task.WhenAll(read, relay).WaitAsync(TimeSpan.FromSeconds(2)); } catch { }
            try { await Task.WhenAll(treeTasks).WaitAsync(TimeSpan.FromSeconds(2)); } catch { }
            return 0;
        }
        catch (Exception e)
        {
            // Never write credentials, raw exceptions or user content to logs.
            if (!connected)
            {
                string error = e is InvalidOperationException && (e.Message is "invalid_key" or "roots_host_not_found" or "roots_auth_rejected" or "multiple_matching_hosts")
                    ? e.Message : e is OperationCanceledException ? "roots_discovery_timeout" : "roots_bridge_unavailable";
                try { await Write(new { type = "auth", ok = false, error }, CancellationToken.None); } catch { }
            }
            return 1;
        }
    }
}
