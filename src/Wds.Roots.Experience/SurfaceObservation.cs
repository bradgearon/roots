// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Globalization;
using System.Text;
using System.Text.Json;
using Wds.Roots.Tree;
using Wds.Roots.Api.Surface;

internal sealed record SurfaceObservation(string Kind, ulong Session, uint Pid, ulong Created, ulong Window,
    long StartUtc, long EndUtc, long StartMono, long EndMono, string ProcessName, int[] Bounds, string Text)
{
    internal static bool ValidProcess(string name) =>
        name.Length is > 4 and <= 128 && name.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) &&
        !name.Any(c => char.IsControl(c) || c is '/' or '\\' or ':' or '*' or '?');
    public static SurfaceObservation Parse(string line, IReadOnlySet<string> excluded)
    {
        if (line.Length > 18000) throw new InvalidDataException("Oversized Surface event.");
        var p = line.Split('\t');
        if (p.Length != 12 || p[0] is not ("uia" or "ocr" or "focused" or "idle"))
            throw new InvalidDataException("Unknown Surface event.");
        static long Signed(string s) => long.Parse(s, NumberStyles.None, CultureInfo.InvariantCulture);
        static ulong Unsigned(string s) => ulong.Parse(s, NumberStyles.None, CultureInfo.InvariantCulture);
        static string Decode(string s) => new UTF8Encoding(false, true).GetString(Convert.FromHexString(s));
        var session = Unsigned(p[1]);
        var pid = uint.Parse(p[2], NumberStyles.None, CultureInfo.InvariantCulture);
        var created = Unsigned(p[3]);
        var window = Unsigned(p[4]);
        var start = Signed(p[5]); var end = Signed(p[6]);
        var startMono = Signed(p[7]); var endMono = Signed(p[8]);
        var process = Decode(p[9]); var text = Decode(p[11]);
        var bounds = p[10].Split(',').Select(x => int.Parse(x, CultureInfo.InvariantCulture)).ToArray();
        bool activity = p[0] is "focused" or "idle";
        if (session == 0 || pid == 0 || created == 0 || window == 0 || !ValidProcess(process) || excluded.Contains(process) ||
            start < 0 || end < start || end > DateTimeOffset.UtcNow.AddMinutes(1).ToUnixTimeMilliseconds() ||
            startMono < 0 || endMono < startMono || endMono - startMono > 15_000_000 ||
            bounds.Length != 4 || bounds[2] < bounds[0] || bounds[3] < bounds[1] ||
            string.IsNullOrWhiteSpace(text) || text.Contains('\0') || Encoding.UTF8.GetByteCount(text) > 8192 ||
            (!activity && (start != end || startMono != endMono)))
            throw new InvalidDataException("Invalid Surface event.");
        return new(p[0], session, pid, created, window, start, end, startMono, endMono, process, bounds, text);
    }
    public static SurfaceObservation FromBinary(ReadOnlySpan<byte> frame,IReadOnlySet<string> excluded)
    {
        var p=SurfaceNativePipe.ReadObservation(frame);
        string kind=p.Kind switch{1=>"uia",2=>"ocr",3=>"focused",4=>"idle",_=>throw new InvalidDataException()};
        bool activity=p.Kind>=3;
        if(p.Session==0||p.Pid==0||p.Created==0||p.Window==0||!ValidProcess(p.Process)||excluded.Contains(p.Process)||
            p.StartUtc<0||p.EndUtc<p.StartUtc||p.EndUtc>DateTimeOffset.UtcNow.AddMinutes(1).ToUnixTimeMilliseconds()||
            p.StartMono<0||p.EndMono<p.StartMono||p.EndMono-p.StartMono>15_000_000||
            p.Bounds[2]<p.Bounds[0]||p.Bounds[3]<p.Bounds[1]||string.IsNullOrWhiteSpace(p.Text)||p.Text.Contains('\0')||
            (!activity&&(p.StartUtc!=p.EndUtc||p.StartMono!=p.EndMono)))
            throw new InvalidDataException("Invalid native binary observation.");
        return new(kind,p.Session,p.Pid,p.Created,p.Window,p.StartUtc,p.EndUtc,p.StartMono,p.EndMono,p.Process,p.Bounds,p.Text);
    }
    internal bool IsOwnDiagnostic()
    {
        if(Kind is not ("uia" or "ocr"))return false;
        string text=Text.Trim();
        return text.StartsWith("Surface: process ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: overlay ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface translation:",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: Tesseract ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: Windows OCR ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: OCR backend ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: tracking ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: detector ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: activity ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: discovery ",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Roots debug |",StringComparison.OrdinalIgnoreCase)||
            text.StartsWith("Surface: no OCR engine",StringComparison.OrdinalIgnoreCase)||
            text.Contains("events accepted into private Tree",StringComparison.OrdinalIgnoreCase)||
            text.Contains("activity intervals committed.",StringComparison.OrdinalIgnoreCase)||
            text.Contains("safety-query-unavailable",StringComparison.OrdinalIgnoreCase)&&text.Contains("OCR",StringComparison.OrdinalIgnoreCase);
    }
    public IReadOnlyList<Observation> ToRows(Guid device, Guid run, long sequence)
    {
        string root = $"local:experience:{device:N}:{run:N}";
        string id = $"{root}:event:{sequence}";
        string parent = $"{root}:session:{Session}";
        bool activity = Kind is "focused" or "idle";
        var result = new List<Observation>();
        void Add(string role, string value) => result.Add(new("record.experience." + role, id, value, "", EndUtc));
        Add("body", activity ? $"{ProcessName}: {Kind}" : Text);
        Add("kind", activity ? "activity.interval" : "observation");
        Add("process", ProcessName);
        Add("parent", parent);
        // UIA and OCR observations emitted by one foreground read share this
        // stable screen identity, even when wall-clock timestamps collide.
        if (!activity) Add("screen", $"{parent}:screen:{StartMono}");
        Add("origin", activity ? "windows.foreground" : "windows." + Kind);
        Add("interval", JsonSerializer.Serialize(new { version = 1, startUtcMs = StartUtc, endUtcMs = EndUtc,
            startMonotonicUs = StartMono, endMonotonicUs = EndMono, state = activity ? Kind : "observed" }));
        Add("evidence", JsonSerializer.Serialize(new { version = 1, processInstance = $"{Pid}:{Created}",
            windowInstance = $"{Session}:{Window}", boundsPx = Bounds,
            coordinateSpace = Kind == "ocr" ? "capture-frame" : Kind == "uia" ? "desktop" : "none",
            method = Kind, confidence = (double?)null }));
        return result;
    }
}
