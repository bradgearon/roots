# Roots Windows Bluetooth telephone

Status: experimental source; not WDK-built, signed, installed, or hardware
qualified here. Two incremental implementations: SCO capability probe, and
a client-initiated narrowband CVSD duplex channel with a local WASAPI bridge.
This is not a fully qualified Bluetooth headset or a replacement for Phone
Link. No AI, Mesh, recording, background microphone or automatic dialing.

## Architecture

Use the profile-driver approach demonstrated by Nefarius BthPS3, not its PS3
L2CAP PSM filter or bus emulation. No third-party driver code is copied.
A distinct custom Bluetooth-enumerated PnP service queries Microsoft's
GUID_BTHDDI_PROFILE_DRIVER_INTERFACE and submits documented BRBs. The custom
GUID is NOT the Bluetooth SIG Hands-Free service UUID. There is no filter or
replacement of a Microsoft driver.

The administrator-restricted, exclusive device interface accepts only
fixed-format QUERY, OPEN, CLOSE, READ and WRITE IOCTLs. OPEN requests one
authenticated encrypted connection to the explicitly selected Bluetooth
address, permits SCO/eSCO or an explicit packet family, requests CVSD with
linear signed PCM16 host voice settings, and queries negotiated channel
information before admitting transfers. The worker requests 8 kHz mono
WASAPI using shared-mode PCM conversion, with one microphone-to-phone and
one phone-to-speaker path. Two read requests can be outstanding and one
write request. Transfer buffers are bounded and owned until completion.
The driver fences callbacks by file object, closes on file cleanup/D0 exit,
and quarantines an instance after ambiguous timeout/failed close. This
lifetime logic still requires WDK static analysis and Driver Verifier.

RFCOMM HFP HF signaling is initiated toward the paired phone's standard
Audio Gateway (0x111F) SDP service. A transport-independent HF state machine handles feature exchange, complete
indicator snapshots, reporting setup, conditional extended error reporting,
and initial microphone/speaker gain synchronization. It consumes unsolicited
+CIEV and gain updates in wire order even during AT transactions. Defaults
advertise only implemented remote PCM gain control (BRSF=16) and CVSD.
No periodic AT+CIND? polling, caller-ID subscription or call control.
The user makes/answers the call manually. No AT dialing or answering is
implemented. Phone Link calling should be disconnected for the test.
The default temporary standard HF SDP advertisement includes the required
Audio service class. Phone-initiated RFCOMM can be selected explicitly.
Incoming SCO server registration/OPEN_CHANNEL_RESPONSE is not implemented.
Some phones initiate SCO themselves or refuse this host-initiated path.
No claim is made that the Android call-audio chooser will expose Roots.

## Build (on Windows x64)

Use Visual Studio 2022 with Desktop development with C++. A full machine-wide
WDK install is not needed for the NuGet path. The scripts locate VS2022 via
vswhere and initialize its x64 build environment. The official VS WDK
integration component and the selected MSVC version's x64 Spectre-mitigated
libraries must be installed to provide the driver toolset. Mitigation is
not disabled. For VS2022 17.14 / MSVC 14.44 the bootstrap installs
Microsoft.VisualStudio.Component.VC.14.44.17.14.x86.x64.Spectre if missing.
Other MSVC versions require their corresponding library component.

    setup-bluetooth-wdk.cmd
    build-bluetooth-telephone.cmd

The build restores dependencies automatically. Standalone setup is optional.
If the VS component is absent, explicitly allow the VS Installer to add it
(elevation may be requested):

    build-bluetooth-telephone.cmd -InstallVsComponent

Or run setup-bluetooth-wdk.cmd -InstallVsComponent first. The VS 2022
Professional/Community/Enterprise component ID is Component.Microsoft.Windows.DriverKit;
Build Tools uses Component.Microsoft.Windows.DriverKit.BuildTools. The script
checks the actual installed toolset even if the installer returns exit code 0.
Close VS normally
if requested. The script does not force-close applications or restart Windows.
If the installer requires a restart, rerun the build afterward.

Pinned NuGet packages: Microsoft.Windows.WDK.x64, Microsoft.Windows.SDK.CPP
and Microsoft.Windows.SDK.CPP.x64, all 10.0.26100.6584 (VS2022 supported kit).
They are restored from nuget.org into the ignored
build/windows-bluetooth-telephone/packages directory and reused. The pinned
NuGet CLI is downloaded from Microsoft's distribution server and its
Authenticode signature checked; restore requires signed packages from the
pinned Microsoft author or NuGet.org repository signing certificates (the
repository signer is restricted to the Microsoft owner). No machine-wide
NuGet settings are changed. Restore logs use detailed verbosity.
The driver imports the NuGet build properties/targets and the user-mode
worker uses matching SDK headers and libraries. No automatic kit upgrades.

Optional: -VsInstallPath "C:\...\2022\..." selects a VS instance. If you
already have a compatible installed WDK, use
build-bluetooth-telephone.cmd -InstalledWdk. No silent fallback.

For an explicitly test-signed development build on a recoverable test system:

    build-bluetooth-telephone.cmd -InstallVsComponent -TestSign

This asks the official WDK MSBuild signing targets to create/use a local
test certificate and sign using SHA-256. It does not set BCD test mode or
install the driver. Verify the resulting INF, catalog, embedded SYS
signature and test certificate before staging. The WDK may create/import a
local signing certificate during this explicitly requested build.
No private key or certificate is committed.

The ordinary build produces an unsigned driver, roots-bt-probe.exe,
roots-bt-telephone.exe, and runs the bounded-PCM queue test. A driver
MSBuild binary log is saved as driver-build.binlog. No driver installation
or machine signing-policy changes. NuGet bootstrap and the Windows build
still require local qualification.

Output: build/windows-bluetooth-telephone.

## RFCOMM diagnostics

To iterate on the user-mode implementation without rebuilding or re-signing
the already installed kernel driver:

    build-bluetooth-telephone.cmd -WorkerOnly

To isolate signaling from the kernel/PCM path:

    launch-bluetooth-telephone.cmd --phone AABBCCDDEEFF --signal-only --trace-hfp

No kernel interface is opened and no microphone or speaker is accessed in
this mode. It runs until Ctrl+C or the RFCOMM socket disconnects. It logs
timestamped mandatory AT commands, responses, negotiated indicator order,
call state changes, and transport errors. Unknown response lines (including
potential caller identities) are redacted; no audio or persistent trace
file is created. Add --trace-hfp to an ordinary bridge invocation for
the same detailed socket/indicator diagnostics and 5-second local heartbeat
(no heartbeat is transmitted to the phone).

WSA 10053 indicates a connection abort reported by the local socket stack;
it does not establish the underlying cause. A failure after CMER but before
SCO OPEN should be investigated as signaling/profile ownership, not a PCM
transfer failure. Disconnect competing phone-call profiles for the test.
If the outbound SLC closes after a few seconds, compare these two modes:

    launch-bluetooth-telephone.cmd --phone AABBCCDDEEFF --signal-only --trace-hfp --advertise-hfp
    launch-bluetooth-telephone.cmd --phone AABBCCDDEEFF --signal-only --trace-hfp --listen-hfp

The former (now the default) advertises a temporary standard HF SDP record
(0x111E, HFP 1.5, CVSD and remote volume control, Audio service class) before
making an outbound RFCOMM connection. The latter
waits up to 120 seconds for the selected paired phone to initiate RFCOMM.
On the phone, open the PC's Bluetooth device details and connect/enable phone
calls if that option is offered. If Android cached the PC before the HF
record existed, start --listen-hfp --signal-only, then manually forget and
re-pair the PC (and remove its old pairing on Windows as needed). The
listener can advertise before pairing but will not accept an unbonded or
non-selected peer. Check that phone-call audio is enabled. Do not override
Android's connection policy or disconnect unrelated devices automatically. SDP registration can fail or coexist with
a conflicting built-in Windows HFP record; successful registration does not
prove that Android chose our record. The listener requests authentication
and encryption, rejects every non-selected/unpaired peer, and unregisters
only its own record when the worker exits. No Windows service or global
Bluetooth policy is changed. In either mode the worker rejects duplicate
incoming sessions rather than taking over a live connection. Use
--signal-only first; phone-initiated SCO acceptance is still not implemented.

The state machine follows the staged setup used by BlueALSA and PipeWire.
It tries BlueALSA's five-field CMER command, falls back to the four-field
form only on a negative final response, enables CMEE when the AG supports
it, and synchronizes VGM/VGS. Optional command rejection is nonfatal;
timeouts, malformed required responses, and required command failures are
fatal. A transport disconnect never triggers an automatic reconnect.
--mic-gain and --speaker-gain set initial local PCM gains (0..15, defaults
15 and 8). Incoming gain changes affect only the bridge's samples, not
Windows endpoint volume. --minimal-hfp reproduces the BRSF=0, four-field
CMER protocol for comparison; --client-only omits the local advertisement.
No unsupported call control, caller ID, battery reports or vendor emulation.

An experimental codec-negotiation comparison is restricted to signaling:

    launch-bluetooth-telephone.cmd --phone AABBCCDDEEFF --signal-only --trace-hfp --negotiate-cvsd

This advertises HFP 1.6 codec negotiation and lists only CVSD (AT+BAC=1)
when supported by both peers, accepts +BCS:1 with AT+BCS=1, and re-advertises
CVSD once if the AG proposes a different codec. It does not initiate audio
or advertise wideband support; the full bridge stays on the basic CVSD path.
The portable hfp_session_test replays negotiation transcripts including the
observed feature mask 3951, asynchronous call/gain updates, rejected optional
commands, CMER fallback, malformed required payloads and codec selection.
hfp_sdp_test verifies the records for all 30 RFCOMM channels and each
supported configuration. Neither test establishes Bluetooth interoperability.

For a repeatable early EOF, capture Android's local Bluetooth logcat around
the failed attempt (with USB debugging explicitly enabled):

    adb logcat -v threadtime

Filter locally for HeadsetService, HeadsetStateMachine, bta_ag, btif_hf,
RFCOMM and SDP (also look for rejected incoming HF, connectionPolicy,
maximum connections, and SLC timeout). Android can reject an HFP session
based on profile policy, bond state or other connected headsets even if AT
commands have succeeded. The AT trace does not identify this policy decision.
Remove personal call details or addresses before sharing.
The EOF itself does not identify the initiating side or the cause.

## Qualification and manual call

1. Review the experimental driver, run WDK analysis, and obtain a suitably
   signed driver package for an isolated recoverable Windows test system.
   For development test signing, enable TESTSIGNING with an elevated
   bcdedit /set testsigning on, reboot, and verify the setting. Test mode
   relaxes kernel signing policy; if Secure Boot blocks this setting, use a
   separate test installation. Keep Memory Integrity enabled and use a signed
   binary. Trust only the public certificate for the actual local test build
   in LocalMachine Root and TrustedPublisher, then stage the matching INF.
   See https://learn.microsoft.com/en-us/windows-hardware/drivers/install/test-signing
   Remove the Roots package and test certificate and restore testsigning off
   (reboot) when testing is finished.
   Do not weaken production Secure Boot, memory integrity or driver signing.
   Stage the signed INF using the standard Windows driver tools.
2. In an elevated shell, run the built roots-bt-probe.exe --provision, then
   roots-bt-probe.exe --query. These register the private local service
   and query SCO/eSCO capability masks. This is not an HFP advertisement.
   If multiple radios exist, provisioning/bridge refuse ambiguity.
3. Pair the phone using Windows Bluetooth settings. Disconnect Phone Link's
   calling function for this phone. Do not disable the Bluetooth stack.
4. Enumerate cached Bluetooth Classic devices and audio endpoints:

       launch-bluetooth-telephone.cmd --list-phones
       launch-bluetooth-telephone.cmd --list-audio

   The device list includes pairing, remembered and connection flags, plus
   Bluetooth class of device. If the phone is missing, open its Bluetooth
   settings and run an explicit Classic inquiry:

       launch-bluetooth-telephone.cmd --discover-phones

   The inquiry runs for about ten seconds (plus enumeration overhead).
   Discovery does not pair devices or open audio. Pair the selected phone
   using Windows Bluetooth settings and confirm paired=yes before starting
   the bridge. A BLE-only association does not establish an HFP connection.

5. Run the worker in an elevated shell, using the actual phone address:

       launch-bluetooth-telephone.cmd --phone AABBCCDDEEFF --mode auto

   Default endpoints are the Windows communications microphone and speaker,
   resolved once per stream. Select explicit IDs with --mic-id "ID" and
   --speaker-id "ID". Use headphones; no echo cancellation is implemented.
   --mode sco or --mode esco restricts the packet family.
   --chunk-ms 5..80 overrides the default and must be a multiple of a
   known radio transfer unit. The default targets 20 ms with known unit,
   30 ms when the unit is unknown.

6. Make or answer a test call on the phone with a consenting participant
   when the worker reports HFP signaling ready. The worker waits at most
   two minutes for a live call, then tries BRB_SCO_OPEN_CHANNEL. It starts
   microphone/speaker I/O only after channel negotiation succeeds.
   Ctrl+C or call termination stops audio, drains pending requests, and
   closes the channel. No captured words/audio are retained.
7. Verify both directions with a known audio signal. Negotiated voice
   settings and nonzero transfer lengths do NOT establish that the host
   transfer data is usable PCM or correctly timed. Test sample rates,
   transfer units, packet order, underruns and device-specific behavior.
   Driver Verifier, radio disconnect, phone disconnect, process kill,
   standby, unpair, and reinstall tests are mandatory before routine use.
8. Stop the worker and run roots-bt-probe.exe --disable to disable the
   private service. Remove only the exact Roots package if desired.

## Remaining work and failure behavior

- A phone-initiated SCO/eSCO request needs per-address SCO_REGISTER_SERVER,
  a lifetime-safe callback/OPEN_CHANNEL_RESPONSE path and UNREGISTER_SERVER.
  This is separate from opening a host-initiated audio connection and is
  not implemented here. If the phone initiates the link first, the worker
  may fail at OPEN. Do not retry blindly, steal the profile or alter system
  drivers. Report the displayed stage and status.
- Host voice settings versus actual controller transport format, data
  buffering and two-read ordering must be verified. eSCO does not itself
  imply wideband mSBC. No transparent codec/mSBC implementation.
- No echo cancellation, long-call clock-drift correction, device-switch
  recovery, call control or autonomous agent.
- Explicit stop or process close tears down local audio; a lower driver's
  cancellation may exceed the requested timeout. A failed/ambiguous open
  or close requires profile requalification rather than reconnecting
  automatically. Do not use on critical or emergency calls.
- Six Stars and Lotus integration are separate subsequent work. Keep this
  manual phone-audio transport independent from existing Surface/Speech.

References:
- https://github.com/arkq/bluez-alsa/blob/master/src/ba-rfcomm.c (MIT; independent implementation reference)
- https://github.com/PipeWire/pipewire/blob/master/spa/plugins/bluez5/backend-native.c (independent implementation reference)
- https://learn.microsoft.com/en-us/windows/win32/api/ws2bth/ns-ws2bth-bth_set_service (Audio service class)
- https://github.com/nefarius/BthPS3 (BSD-3-Clause; reference only)
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/using-the-bluetooth-driver-stack
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/creating-a-sco-client-connection-to-a-remote-device
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/accepting-sco-connections-in-a-bluetooth-profile-driver
- https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/bthddi/ns-bthddi-_brb_sco_open_channel
- https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/bthddi/ns-bthddi-_brb_sco_transfer
- https://learn.microsoft.com/en-us/windows/win32/bluetooth/bluetooth-and-connect
