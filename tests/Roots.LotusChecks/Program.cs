// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Security.Cryptography;
using Wds.Roots.Api.Lotus;
using Wds.Roots.Api.Translation;

static void Check(bool condition, string message) { if (!condition) throw new Exception(message); }
static async Task Throws<T>(Task operation) where T : Exception
{
    try { await operation; } catch (T) { return; }
    throw new Exception("Expected " + typeof(T).Name);
}
static TranslationRequest Input(string text) => new() { Text = text, TargetLang = "en" };

var fake = new ControlledTranslation();
var lotus = new LocalTranslationLotus(fake, 4);
using var cancelled = new CancellationTokenSource();
var first = lotus.TranslateAsync(Input("first"), default);
var second = lotus.TranslateAsync(Input("second"), default);
var third = lotus.TranslateAsync(Input("third"), cancelled.Token);
var fourth = lotus.TranslateAsync(Input("fourth"), default);
Check(lotus.Status().Active == 4, "Four requests must be independently active.");
await Throws<InvalidOperationException>(lotus.TranslateAsync(Input("overflow"), default));
fake.Complete("second");
Check((await second).Translation == "second translated" && !first.IsCompleted, "Out-of-order result must not wait.");
cancelled.Cancel();
await Throws<OperationCanceledException>(third);
fake.Fail("fourth");
await Throws<IOException>(fourth);
fake.Complete("first");
await first;
var stats = lotus.Status();
Check(stats.Active == 0 && stats.Completed == 2 && stats.Failed == 1 &&
    stats.Cancelled == 1 && stats.Rejected == 1 && stats.LatencyCounts.Sum() == 2, "Lease cleanup and counters.");
var again = lotus.TranslateAsync(Input("again"), default);
fake.Complete("again");
await again;
Check(lotus.Status().Completed == 3, "Reusable handle after cancellation and failure.");

using var key = ECDsa.Create(ECCurve.NamedCurves.nistP256);
using var other = ECDsa.Create(ECCurve.NamedCurves.nistP256);
long now = 1_000_000;
var manifest = new LotusManifest("peer1", "translation", 1, "language.translate", "trusted", 4, now + 1000);
var signature = LotusRecords.Sign(LotusRecords.Encode(manifest), key);
Check(LotusRecords.VerifyManifest(manifest, signature, "peer1", "trusted", key, now), "Valid manifest.");
Check(!LotusRecords.VerifyManifest(manifest with { MaxInFlight = 5 }, signature, "peer1", "trusted", key, now), "Manifest tamper.");
Check(!LotusRecords.VerifyManifest(manifest, signature, "peer1", "public", key, now), "Wrong scope.");
Check(!LotusRecords.VerifyManifest(manifest, signature, "peer1", "trusted", other, now), "Wrong key.");
Check(!LotusRecords.VerifyManifest(manifest, signature, "peer1", "trusted", key, now + 1000), "Expired manifest.");
var cursor = new PeerMovementCursor("peer1", "trusted", "instance");
var movement = new PeerMovement("peer1", "trusted", "instance", 1, "lan:test", now + 100);
var moveSignature = LotusRecords.Sign(LotusRecords.Encode(movement), key);
Check(cursor.Accept(movement, moveSignature, key, now), "First movement.");
Check(!cursor.Accept(movement, moveSignature, key, now), "Replay.");
Check(!cursor.Accept(movement with { Locator = "lan:other", Sequence = 2 }, moveSignature, key, now), "Tampered locator.");
Check(cursor.Hint(now + 100) == null, "Expired route is not eligible.");
var newMove = movement with { Sequence = 2, Locator = "lan:new", ExpiresUnixMs = now + 200 };
Check(cursor.Accept(newMove, LotusRecords.Sign(LotusRecords.Encode(newMove), key), key, now + 101), "Updated route.");
Check(cursor.Hint(now + 101)?.Locator == "lan:new", "Updated hint.");
Check(!cursor.Accept(movement with { ExpiresUnixMs = now + 200 },
    LotusRecords.Sign(LotusRecords.Encode(movement with { ExpiresUnixMs = now + 200 }), key), key, now + 101), "Old sequence after expiry.");

var ledger = new LotusChunkLedger(2, now + 1000);
var a = ledger.Claim(0, "a", now, now + 100)!;
var b = ledger.Claim(1, "b", now, now + 200)!;
Check(ledger.Claim(0, "b", now, now + 100) == null, "No duplicate active claim.");
Check(ledger.Accept(b, "second"u8, now + 1) != null, "Independent out-of-order acceptance.");
Check(ledger.Accept(b, "second"u8, now + 2) == null, "Duplicate rejected.");
var retry = ledger.Claim(0, "b", now + 100, now + 300)!;
Check(retry.Epoch > a.Epoch && ledger.Accept(a, "old"u8, now + 101) == null, "Old attempt fenced.");
Check(ledger.Accept(retry with { Participant = "a" }, "wrong"u8, now + 102) == null, "Wrong participant.");
Check(ledger.Accept(retry, "new"u8, now + 103) != null && ledger.Snapshot().Length == 2, "Accepted once.");
var stop = new LotusChunkLedger(1, now + 1000);
var pending = stop.Claim(0, "a", now, now + 100)!;
stop.Cancel();
Check(stop.Accept(pending, "late"u8, now + 1) == null && stop.Claim(0, "b", now, now + 100) == null, "Cancellation fence.");
Console.WriteLine("Lotus local concurrency, signed records, movement cursor and chunk fencing checks passed.");

sealed class ControlledTranslation : ITranslationService
{
    readonly System.Collections.Concurrent.ConcurrentDictionary<string, TaskCompletionSource<TranslationResponse>> requests = new();
    public Task<TranslationResponse> TranslateAsync(TranslationRequest request, CancellationToken token)
    {
        var completion = new TaskCompletionSource<TranslationResponse>(TaskCreationOptions.RunContinuationsAsynchronously);
        if (!requests.TryAdd(request.Text, completion)) throw new InvalidOperationException("Duplicate input.");
        return completion.Task.WaitAsync(token);
    }
    public void Complete(string text) => requests[text].SetResult(new TranslationResponse { Translation = text + " translated" });
    public void Fail(string text) => requests[text].SetException(new IOException("Test failure."));
}
