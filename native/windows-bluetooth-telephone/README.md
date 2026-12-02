# Roots Windows Bluetooth telephone — qualification increment

Status: experimental source, not WDK-built or hardware-qualified. The current
module is a read-only SCO/eSCO system-capability probe, NOT a working headset.
It does not advertise the HFP UUID, open a voice connection, capture or render
audio, or place calls. It makes no changes to Phone Link, Surface, or Six Stars.

## Architecture

Use the profile-driver approach demonstrated by Nefarius BthPS3, not its PS3
L2CAP PSM filter or bus emulation. No third-party driver code is copied. Our
custom Bluetooth-enumerated service obtains the documented
GUID_BTHDDI_PROFILE_DRIVER_INTERFACE and submits BRBs to the installed Windows
stack. Its distinct service GUID is for the local PnP profile binding only;
it is NOT the Bluetooth SIG Hands-Free service UUID. The future user-mode
HFP implementation must separately advertise/resolve the standard HF/AG
SDP records and negotiate a valid RFCOMM service-level connection.

Current source exposes only a fixed-size, administrator-restricted read-only
IOCTL for BRB_SCO_GET_SYSTEM_INFO. The transient WDF interface reference is
released after the request. The driver returns raw radio capability masks and
separate submission and BRB statuses. A feature flag does not prove an actual
voice link, PCM access, or coexistence with another profile.

## Local build and qualification

1. Use an x64 Visual Studio Developer Command Prompt with the matching WDK
   installed. Run build-bluetooth-telephone.cmd. No install runs from the build.
2. Review the unsigned package and obtain a suitable signed driver for an
   isolated Windows test system. Do not weaken production driver-signing,
   Secure Boot or memory-integrity settings. Stage the signed INF with the
   standard Windows driver tools and verify the package before provisioning.
3. In an elevated shell on the test system, run the built roots-bt-probe.exe
   --provision. This calls BluetoothSetLocalServiceInfo with the private
   service GUID, triggering the matching BTHENUM device instance. It refuses
   multiple local radios until explicit radio selection is implemented.
4. Run roots-bt-probe.exe --query. Record the status, SCO/eSCO flags, packet
   types, formats, transfer unit and channel limit. Test after radio
   disable/enable and device removal, and verify that other Bluetooth devices
   remain functional. Run Driver Verifier on a recoverable test system.
5. Run roots-bt-probe.exe --disable to remove/disable the custom local
   service. Remove only the exact Roots driver package via standard Windows
   driver administration if desired.

Build output: build/windows-bluetooth-telephone. No actual WDK build, signed
binary, device installation, SCO transfer or end-to-end call is claimed.

## Next milestones (not implemented)

- Qualify remote-device enumeration and the authorized phone's Bluetooth
  address. Use explicit paired-device selection. No global filter.
- Implement RFCOMM HFP HF signaling in the user-mode worker. Do not confuse
  the custom PnP service GUID with HFP's standard service class.
- Register per-remote-address SCO server with BRB_SCO_REGISTER_SERVER and
  properly reference callback objects, fence disconnects and implement
  OPEN_CHANNEL_RESPONSE. Also support OPEN_CHANNEL when appropriate after
  service-level negotiation. Report conflicting address registrations
  rather than taking over another profile or modifying Windows drivers.
- Implement asynchronous bounded SCO_TRANSFER read/write queues, close and
  unregister on cancellation, removal, suspend and disconnect. Validate
  actual host transfer format, packet sizes, narrowband CVSD and negotiated
  eSCO; do not assume eSCO implies wideband. mSBC is separate qualification.
- Use ordinary WASAPI capture from the selected physical microphone and
  WASAPI render to the selected speaker/headphones. Resample to the measured
  negotiated format; no virtual microphone or virtual audio driver is needed
  if direct duplex SCO audio is available. Add mute, echo cancellation,
  underrun metrics, explicit session start/stop and no recording by default.
- Expose an independent local Telephone module before any Six Stars or
  distributed intelligence integration. No automatic dialing in this stage.

Sources and design references:
- https://github.com/nefarius/BthPS3 (profile driver, BSD-3-Clause; reference only)
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/installing-a-bluetooth-device
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/using-the-bluetooth-driver-stack
- https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/bthddi/ns-bthddi-_brb_sco_get_system_info
- https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/bthddi/ns-bthddi-_brb_sco_register_server
- https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/creating-a-sco-client-connection-to-a-remote-device
