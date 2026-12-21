# Live MEOW rooms — first network increment

The desktop's authenticated Lotus registry allocates the same canonical
`root://id/<leader-pin>/lotus/<id>` address as cognitive Lotus work. The
room is a distinct operation namespace on that address, not an ordinary
cognitive job. Any existing, non-blocked Roots Mesh binding in the
address's identity domain may discover, join, read and steer an opted-in
room. No additional room approval or participant list. A room address
alone is not an authentication credential. Do not publish a console
containing private information you do not wish to share with bound peers.

1. Start the Roots desktop host and bind the Android Roots client.
2. Use the existing **authenticated loopback** administration API (the
   configured host port and X-SixStars-Token) to POST
   `/api/tree/v1/lotus/cognitive/rooms/register` with JSON:
   `{"title":"Development","encounter":true}`.
   Use encounter=false for the private Mesh identity domain. Response includes address, title and directory.
3. Build roots and roots-rax-host, and rebuild the managed host and Android
   app from this branch. Start one resident console with:
   ```powershell
   roots.exe run --model $model --meow --room-dir $room.directory --elastic-kv --context 8192 --attention mesh
   ```
   Here $room is the parsed registration response. Existing --fabric-observe
   may be used independently. To enable owner-opted-in automatic public web\n   retrieval, add `--web-spool DIR --web-auto` and run the web worker against\n   the same directory. No additional room permission is required.
4. Open Roots > Live Rooms, select the bound leader and room, or
   paste its address. Send a message while idle and another during a long
   generation. The console submits remote messages via the same native
   pipe writer and MEOW steering protocol as local input. No second model.
5. Disconnect/reconnect. The phone reloads the latest bounded transcript
   snapshot. Closing the phone does not stop the desktop model. Closing
   the console closes this room; register a new room for another process.

The bridge is a private owner-local mailbox, not the general-purpose GPU
Fabric event ring. It keeps a bounded 64 KiB transcript tail and samples it
at up to 10 Hz, with a heartbeat. Android requests snapshots once per
second while foregrounded via existing Axon control routing. This is not
persistent full-duplex transport, a durable full history, a shared KV
archive, or measured token-stream performance. A Received receipt proves
mailbox admission only; the console reports applied MEOW updates using its
existing native receipts. Claimed inputs are never silently replayed after
an uncertain crash. Retry a failed network send with the same request ID.
A maximum of eight queued messages and 1024 retained receipts per room is
enforced. Stop the console before archiving its private room directory.
New room registration is deliberately owner-local; no arbitrary path or
model executable is accepted over Mesh. Removing the local room.json
stops further native mailbox consumption; binding checks also gate every
remote call. Already admitted native work cannot be recalled.

Qualification: confirm unbound or blocked peer cannot list/open/send, bound peers can join without a second grant, spoofed
leader fails, identical request ID is idempotent, differing text conflicts,
idle and live messages reach the same process, late steering is reported,
phone disconnect does not stop inference, and stale heartbeat reports
Disconnected. Test Unicode and concurrent senders. The first increment
does not implement automatic multi-model participation, desktop GUI room
registration, persisted Android address index, or cellular routing beyond
the existing authorized Mesh routes. Windows native, managed and Android
build/device qualification is required.

## Android composer and speaker presentation

The mobile room uses a compact room header, collapsible discovery/address
controls, and a multiline native EditText in a separate bottom composer.
The root applies the union of system-bar, cutout and IME insets on API 30+;
older devices retain adjustResize. Text and hints use the Roots palette.
Transcript updates scroll directly, without focus-moving fullScroll calls.
New drafts are preserved while an earlier send is awaiting its receipt;
retry continues to use the original request ID and text. The room's native
speaker label is the configured model filename; MEOW names execution, not a
participant. Older native hosts retain their old transcript labels. No
fabricated avatar identities, participant counts, or message timestamps.

Device acceptance: open a room, type a multiline message with the keyboard
open in portrait and landscape; confirm the caret, composer and Send button
remain visible. Generate a long response while typing, scroll back and
return to the end, send with the keyboard visible, and simulate a lost
receipt followed by Retry. Verify the new draft is not cleared by the old
receipt. Rebuild Android for the layout; rebuild roots for speaker labels.

## Automatic public web retrieval in a room

Run the existing native worker (or the Python worker, not both) with the
same spool directory used by the console:

```powershell
.\build\fabric-web\Release\roots-web.exe --spool U:\RootsCache\web-requests --gpu
.\build\rax-ordered\Release\roots.exe run --model $model --meow --room-dir $room.directory --elastic-kv --context 8192 --attention mesh --web-spool U:\RootsCache\web-requests --web-auto
```

Use separate terminals. Both local and remote human turns can initiate a
model-generated WEB_SEARCH or WEB_FETCH using the existing bounded protocol
(one automatic request per normal turn). Model-generated queries/URLs may
leave the mesh; enabling this is a room-owner choice, announced in the
transcript. Do not share private content in this mode. Remote messages are
still ordinary user input/live steering, not console slash commands; no
remote /read, /quit or /clear dispatch is introduced. Automatic observations
and evidence follow-ups remain ineligible to start automatic web jobs.

The native argument self-test covers the exact combined invocation,
manual-only mode, and rejection of missing spool/non-MEOW/non-chat modes.
`--check-args` reports room, web_spool and web_auto without model loading.
Windows build and a live Android-to-room search still require qualification.
