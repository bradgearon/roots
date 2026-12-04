using System.Text.RegularExpressions;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

// The journal may be read by remote Lotus members. Keep raw exception and
// native process output on the executing desktop; expose a bounded, safe
// stage and known failure reason on the wire.
internal sealed class CognitiveExecutionDiagnostic
{
    internal string Stage { get; set; } = "Execution admission";
    static readonly string[] KnownReasons=[
        "The initial native state qualification supports Windows x64.",
        "Choose the extracted pinned Roots llama.cpp b11960 engine pack.",
        "Poetic Lotus requires the pinned llama.cpp b11960 build.",
        "Paging requires the patched engine. Rebuild with build-poetic-quest.cmd.",
        "GPU paging requires the paired CUDA engine. Run build-poetic-quest.cmd (without -Cpu).",
        "Quest requires the patched b11960 engine. Run build-poetic-quest.cmd.",
        "Prepared engine/model changed; prepare again.",
        "Engine dependencies changed.",
        "Unexpected private Poetic model server.",
        "Native paging requires the verified 4096-token slot layout.",
        "A Poetic operation is already active.",
        "Native restore did not consume the verified core checkpoint.",
        "Native completion did not use the exact bounded prompt.",
        "Native saved token list differs from requested prefill.",
        "Native completion metrics or result bounds.",
        "Experimental native provider unavailable.",
        "The selected worker's mapped model and engine must match the native state profile."
    ];

    internal static string Describe(Exception error)
    {
        if(KnownReasons.Contains(error.Message,StringComparer.Ordinal))return error.Message;
        var exit=Regex.Match(error.Message,@"^Poetic Lotus process \d+ exited with code -?\d+ \(0x[0-9A-Fa-f]{8}\)\.");
        if(exit.Success)return exit.Value+" See the local report for native stderr.";
        var port=Regex.Match(error.Message,@"^Cannot bind local TCP port \d+ at 127\.0\.0\.1 \([A-Za-z]+\)\.");
        if(port.Success)return port.Value+" Check for another process using the native inference port.";
        var rejected=Regex.Match(error.Message,@"^Native Poetic inference/slot request rejected: \d{3}$");
        if(rejected.Success)return rejected.Value+".";
        return error is TimeoutException?"The native operation timed out.":error is OperationCanceledException?
            "The operation was cancelled or its lease expired.":"See the local report for the exception details.";
    }
    internal static string Redact(string value)=>Regex.Replace(value,@"(?i)(?<![0-9a-f])[0-9a-f]{64,}(?![0-9a-f])","[redacted hex credential/digest]");
    internal string Report(Exception error,Guid request)
    {
        string reason=Describe(error);
        string reference=request.ToString("N");
        string file=Path.Combine(PoeticProvider.DirectoryPath,"diagnostics","last-failure.json");
        try{
            PoeticProvider.EnsurePrivate(Path.GetDirectoryName(file)!);
            string detail=Redact(error.ToString());
            if(detail.Length>64000)detail=detail[..64000];
            PoeticProvider.Atomic(file,new{request=reference,at=DateTimeOffset.UtcNow,stage=Stage,type=error.GetType().Name,reason,detail});
            Console.Error.WriteLine($"Lotus failure {reference} · {Stage} · {error.GetType().Name}: {reason} Local report: {file}");
            return $"Execution failed during {Stage}: {error.GetType().Name}. {reason} Diagnostic reference: {reference[..12]}. Desktop: Lotuses/Poetic/diagnostics/last-failure.json.";
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or InvalidOperationException){
            Console.Error.WriteLine($"Lotus failure {reference} · {Stage} · {error.GetType().Name}: {reason}. Local report unavailable: {e.GetType().Name}.");
            return $"Execution failed during {Stage}: {error.GetType().Name}. {reason} Diagnostic reference: {reference[..12]}. Could not write local report; see desktop console.";
        }
    }
}
