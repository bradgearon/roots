# Telephone Lotus — fixed caller, durable purpose

The working Windows Bluetooth bridge is the transport. This feature is a
separate Lotus, not another speech-translation overlay. It follows the
Astral Stream research pattern: persistent purpose, bounded structured
records, checkpoint after accepted work, knowledge needs, explicit
completion or blocked outcome. It does not run the original multi-Star
research planner/interviewer/integrator loop. One actor (astral-stream)
and one voice remain fixed for the entire Lotus.

## Initial user flow

The Roots Lotus page presents Who to call and Notes. Device selection and
optional approved private Axon recipients are connection settings rather
than part of the task. Start authorizes exactly one manually dialed test
attempt. Do not place calls automatically or replay an interrupted call.
The caller identifies itself as AI and requests the participant's consent
before substantive conversation. Use a consenting test participant only.
Neither accepting a Bluetooth link nor a model's response authorizes
transactions, impersonation, sensitive disclosures, or further calls.

A session moves Draft -> AwaitingCall -> Listening -> Thinking -> Speaking,
then repeats the same actor's conversation turn. Terminal states are
Completed, Blocked, Interrupted and Canceled. The worker is fenced by an
attempt ID. Outcomes and reasons are retained, but a crash is not success.
A user must explicitly start another permitted attempt; never retry a
side-effecting call because a mesh connection reappeared.

## Turn and knowledge contracts

At a full acoustic pause, ASR produces one remote-party utterance. The
first pass uses RMS activity with one second of trailing silence; this is
a bounded heuristic, not semantic certainty. Continuous speech that hits
the hard cap is not treated as a finished turn. Half-duplex agent speech
prevents feedback while delivering the response. No raw audio files.
AV1-compatible line records:
- SAY|short utterance
- NOTE|updated task summary, with observed facts and uncertainty
- NEED|short topic
- STATE|CONTINUE/DONE/BLOCKED|reason

Do not put untrusted callee or mesh text into the system instructions.
Validate every record before speaking or checkpointing. Do not treat
model completion as proof a remote action happened; a human-confirmed
answer/outcome is required. Completion is after the final local
audio delivery acknowledgement, not simply model EOS. Owner ends the
physical call in the initial manual test.

The existing private Mesh need/deliver path carries explicit search
topics to selected authorized peers over pinned TLS. It retrieves
existing graph records, not arbitrary LLM inference. Keep the request
and result/evidence digest in the owning Lotus. A remote topic requires
the owner's explicit approval; no callee name, notes, private transcript
or audio is broadcast. The local lookup uses already retained graph
knowledge. No result is also a legitimate outcome. General distributed
generation requires a new negotiated capability and is not implied by
the translation-only Lotus compute profile.

## Release gates

No dialing, emergency calls, automatic hangup, payments, caller-ID
collection, recording or public mesh broadcast. No production claim
before Windows builds, simulated transcript tests and consenting
end-to-end manual call qualification. Later dial support can use HFP
ATD with explicit user confirmation and number validation; the Android
phone remains the cellular gateway, so no separate dialer app is
inherently required.
