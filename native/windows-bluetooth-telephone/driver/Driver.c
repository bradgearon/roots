// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Experimental, exclusive Bluetooth profile driver. No filters, hooks,
// arbitrary BRBs, call signaling, transparent codecs or background capture.
#include <ntddk.h>
#include <wdf.h>
#include <bthdef.h>
#include <bthioctl.h>
#include <bthddi.h>
#include <initguid.h>
#include <bthguid.h>
#include "../protocol.h"

#define TAG 'ScRR'
#define PCM_FORMAT (SCO_VS_IN_CODING_LINEAR | SCO_VS_IN_DATA_FORMAT_2C | \
                    SCO_VS_IN_SAMPLE_SIZE_16BIT | SCO_VS_AIR_CODING_FORMAT_CVSD)
#define SCO_PACKETS (SCO_HV1|SCO_HV2|SCO_HV3)
#define ESCO_PACKETS (SCO_EV3|SCO_EV4|SCO_EV5)

typedef struct _FILE_STATE {
    volatile LONG Disconnected;
    BOOLEAN Attempted; // under Control lock; one opening attempt per handle
    BOOLEAN Closed;    // prevents a queued OPEN after file cleanup
    // Per-file immutable address and one-shot incoming notification slot.
    // Only the server callback writes the slot, publishing via interlocked
    // operations. No lower-stack calls at DISPATCH_LEVEL.
    BTH_ADDR IncomingAddress;
    volatile LONG Listening;
    volatile LONG Pending; // 0 empty, -1 being written, 1 ready, 2 consumed
    volatile LONG Indications;
    SCO_LINK_TYPE IncomingLinkType;
    SCO_CHANNEL_HANDLE IncomingHandle;
} FILE_STATE;
WDF_DECLARE_CONTEXT_TYPE_WITH_NAME(FILE_STATE, FileState)

typedef struct _DEVICE_STATE {
    WDFWAITLOCK Control;  // open, close, file cleanup, D0 exit
    WDFWAITLOCK State;    // brief access to channel and transfer counters
    KEVENT Drained;
    WDFFILEOBJECT Owner; // explicitly referenced while published
    BTH_ADDR Address;
    SCO_CHANNEL_HANDLE Channel;
    ULONG Reads, Writes;
    BOOLEAN Closing, Powered, Quarantined;
    WDFFILEOBJECT ServerOwner; // separate reference for registration lifetime
    SCO_SERVER_HANDLE Server;
    ULONG ServerPackets, ServerTransferUnit;
} DEVICE_STATE;
WDF_DECLARE_CONTEXT_TYPE_WITH_NAME(DEVICE_STATE, DeviceState)

DRIVER_INITIALIZE DriverEntry;
EVT_WDF_DRIVER_DEVICE_ADD RootsAdd;
EVT_WDF_IO_QUEUE_IO_DEVICE_CONTROL RootsControl;
EVT_WDF_FILE_CLEANUP RootsCleanup;
EVT_WDF_DEVICE_D0_ENTRY RootsD0Entry;
EVT_WDF_DEVICE_D0_EXIT RootsD0Exit;

static NTSTATUS Profile(WDFDEVICE device, BTH_PROFILE_DRIVER_INTERFACE* profile)
{
    NTSTATUS status;
    RtlZeroMemory(profile, sizeof(*profile));
    status = WdfFdoQueryForInterface(device, &GUID_BTHDDI_PROFILE_DRIVER_INTERFACE,
        (PINTERFACE)profile, (USHORT)sizeof(*profile),
        BTHDDI_PROFILE_DRIVER_INTERFACE_VERSION_FOR_QI, NULL);
    if (!NT_SUCCESS(status)) return status;
    if (!profile->BthAllocateBrb || !profile->BthFreeBrb) {
        if (profile->Interface.InterfaceDereference)
            profile->Interface.InterfaceDereference(profile->Interface.Context);
        return STATUS_NOT_SUPPORTED;
    }
    return STATUS_SUCCESS;
}
static VOID ReleaseProfile(BTH_PROFILE_DRIVER_INTERFACE* p)
{
    if (p->Interface.InterfaceDereference)
        p->Interface.InterfaceDereference(p->Interface.Context);
}
static NTSTATUS Submit(WDFDEVICE device, PBRB brb, ULONG bytes, LONG timeoutMs)
{
    WDF_MEMORY_DESCRIPTOR arg;
    WDF_REQUEST_SEND_OPTIONS options;
    NTSTATUS status;
    WDF_MEMORY_DESCRIPTOR_INIT_BUFFER(&arg, brb, bytes);
    WDF_REQUEST_SEND_OPTIONS_INIT(&options, WDF_REQUEST_SEND_OPTION_TIMEOUT);
    WDF_REQUEST_SEND_OPTIONS_SET_TIMEOUT(&options, WDF_REL_TIMEOUT_IN_MS(timeoutMs));
    status = WdfIoTargetSendInternalIoctlOthersSynchronously(
        WdfDeviceGetIoTarget(device), NULL, IOCTL_INTERNAL_BTH_SUBMIT_BRB,
        &arg, NULL, NULL, &options, NULL);
    return status == STATUS_TIMEOUT ? STATUS_IO_TIMEOUT : status;
}
static NTSTATUS Result(NTSTATUS status, const BRB_HEADER* h)
{
    if (!NT_SUCCESS(status)) return status;
    if (!NT_SUCCESS(h->Status)) return h->Status;
    return h->BtStatus == BTH_ERROR_SUCCESS ? STATUS_SUCCESS : STATUS_DEVICE_PROTOCOL_ERROR;
}

static NTSTATUS QuerySco(WDFDEVICE device, ROOTS_SCO_INFO* result)
{
    BTH_PROFILE_DRIVER_INTERFACE profile;
    struct _BRB_SCO_GET_SYSTEM_INFO* brb;
    NTSTATUS status = Profile(device, &profile);
    if (!NT_SUCCESS(status)) return status;
    brb = (struct _BRB_SCO_GET_SYSTEM_INFO*)profile.BthAllocateBrb(BRB_SCO_GET_SYSTEM_INFO, TAG);
    if (!brb) { ReleaseProfile(&profile); return STATUS_INSUFFICIENT_RESOURCES; }
    status = Submit(device, (PBRB)brb, sizeof(*brb), 5000);
    result->Version = ROOTS_SCO_ABI;
    result->Size = sizeof(*result);
    result->SubmissionStatus = status;
    result->BrbStatus = brb->Hdr.Status;
    result->BluetoothStatus = brb->Hdr.BtStatus;
    if (NT_SUCCESS(Result(status, &brb->Hdr))) {
        result->Features = brb->Features;
        result->MaxChannels = brb->MaxChannels;
        result->TransferUnitMs = brb->TransferUnit;
        result->PacketTypes = brb->PacketTypes;
        result->DataFormats = brb->DataFormats;
        result->SupportsSco = (brb->Features & SCO_FEATURE_SCO_LINKS) != 0;
        result->SupportsEsco = (brb->Features & SCO_FEATURE_ESCO_LINKS) != 0;
    }
    profile.BthFreeBrb((PBRB)brb);
    ReleaseProfile(&profile);
    // Report both lower-layer statuses even if the radio rejected the query.
    return STATUS_SUCCESS;
}

// No pageable code, locks, I/O, or user buffers in the DISPATCH_LEVEL callback.
// A file object, not a mutable device-wide generation, fences late callbacks.
static VOID ScoNotify(PVOID context, SCO_INDICATION_CODE code, PSCO_INDICATION_PARAMETERS parameters)
{
    WDFFILEOBJECT file = (WDFFILEOBJECT)context;
    if (code == ScoIndicationAddReference) WdfObjectReference(file);
    else if (code == ScoIndicationReleaseReference) WdfObjectDereference(file);
    else if (code == ScoIndicationRemoteDisconnect) {
        InterlockedExchange(&FileState(file)->Disconnected, 1);
        if (parameters) parameters->Parameters.Disconnect.CloseNow = TRUE;
    }
}

// Registered for exactly one selected remote address. The server owner
// reference is retained until unregister is confirmed (or quarantined).
static VOID ScoIncoming(PVOID context, SCO_INDICATION_CODE code, PSCO_INDICATION_PARAMETERS parameters)
{
    WDFFILEOBJECT file = (WDFFILEOBJECT)context;
    FILE_STATE* f = FileState(file);
    if (code == ScoIndicationAddReference) { WdfObjectReference(file); return; }
    if (code == ScoIndicationReleaseReference) { WdfObjectDereference(file); return; }
    if (code != ScoIndicationRemoteConnect || !parameters ||
        parameters->BtAddress != f->IncomingAddress ||
        !InterlockedCompareExchange(&f->Listening, 0, 0)) return;
    InterlockedIncrement(&f->Indications);
    if (InterlockedCompareExchange(&f->Pending, -1, 0) != 0) return;
    f->IncomingLinkType = parameters->Parameters.Connect.Request.LinkType;
    // The WDK OPEN_CHANNEL_RESPONSE contract uses the lower stack's
    // incoming connection handle. Never accept a handle from user mode.
    f->IncomingHandle = parameters->ConnectionHandle;
    InterlockedExchange(&f->Pending, 1);
}

static BOOLEAN Disconnected(WDFFILEOBJECT file)
{
    return InterlockedCompareExchange(&FileState(file)->Disconnected, 0, 0) != 0;
}

// Called with Control held. Never hold State across a BRB or wait. A failed
// close quarantines this device instance rather than opening a second channel.
static VOID SetLowerResult(ROOTS_SCO_CHANNEL_INFO* output, NTSTATUS submitted, const BRB_HEADER* header)
{
    output->SubmissionStatus = submitted;
    output->BrbStatus = header->Status;
    output->BluetoothStatus = header->BtStatus;
    output->LowerStatusValid = TRUE;
}

// Called with Control held, never from the callback. Disable notification
// publication before deregistering. A failed deregistration keeps the owner
// reference and prevents any new channel or registration on this instance.
// Cleanup / D0 exit can retry a known handle. If the lower stack returned an
// ambiguous registration without a handle, require recovery of the test
// system instead of freeing a potentially referenced callback context.
static NTSTATUS UnregisterLocked(WDFDEVICE device, WDFFILEOBJECT expected)
{
    DEVICE_STATE* s = DeviceState(device);
    WDFFILEOBJECT owner = s->ServerOwner;
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_UNREGISTER_SERVER* brb;
    NTSTATUS status;
    if (!owner) return STATUS_SUCCESS;
    if (expected && owner != expected) return STATUS_ACCESS_DENIED;
    InterlockedExchange(&FileState(owner)->Listening, 0);
    if (!s->Server) { s->Quarantined = TRUE; return STATUS_DEVICE_NOT_READY; }
    status = Profile(device, &p);
    if (NT_SUCCESS(status)) {
        brb = (struct _BRB_SCO_UNREGISTER_SERVER*)p.BthAllocateBrb(BRB_SCO_UNREGISTER_SERVER, TAG);
        if (!brb) status = STATUS_INSUFFICIENT_RESOURCES;
        else {
            brb->BtAddress = FileState(owner)->IncomingAddress;
            brb->ServerHandle = s->Server;
            status = Result(Submit(device, (PBRB)brb, sizeof(*brb), 5000), &brb->Hdr);
            p.BthFreeBrb((PBRB)brb);
        }
        ReleaseProfile(&p);
    }
    if (NT_SUCCESS(status)) {
        s->ServerOwner = NULL; s->Server = NULL;
        s->ServerPackets = 0; s->ServerTransferUnit = 0;
        WdfObjectDereference(owner);
    } else {
        s->Quarantined = TRUE;
        KdPrintEx((DPFLTR_IHVDRIVER_ID, DPFLTR_ERROR_LEVEL,
            "Roots Bluetooth: SCO unregister failed %08X; context quarantined\n", (ULONG)status));
    }
    return status;
}

static NTSTATUS CloseLocked(WDFDEVICE device, WDFFILEOBJECT expected)
{
    DEVICE_STATE* s = DeviceState(device);
    WDFFILEOBJECT owner;
    SCO_CHANNEL_HANDLE channel;
    BTH_ADDR address;
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_CLOSE_CHANNEL* brb;
    NTSTATUS status = STATUS_SUCCESS;
    NTSTATUS serverStatus = UnregisterLocked(device, expected);
    WdfWaitLockAcquire(s->State, NULL);
    owner = s->Owner;
    if (!owner) { WdfWaitLockRelease(s->State); return serverStatus; }
    if (expected && owner != expected) {
        WdfWaitLockRelease(s->State); return STATUS_ACCESS_DENIED;
    }
    s->Closing = TRUE;
    channel = s->Channel;
    address = s->Address;
    WdfWaitLockRelease(s->State);
    // Transfer requests have a bounded lower-target timeout; all request
    // buffers and BRBs remain alive until completion/cancellation returns.
    KeWaitForSingleObject(&s->Drained, Executive, KernelMode, FALSE, NULL);
    if (channel && !Disconnected(owner)) {
        status = Profile(device, &p);
        if (NT_SUCCESS(status)) {
            brb = (struct _BRB_SCO_CLOSE_CHANNEL*)p.BthAllocateBrb(BRB_SCO_CLOSE_CHANNEL, TAG);
            if (!brb) status = STATUS_INSUFFICIENT_RESOURCES;
            else {
                brb->BtAddress = address;
                brb->ChannelHandle = channel;
                status = Result(Submit(device, (PBRB)brb, sizeof(*brb), 5000), &brb->Hdr);
                p.BthFreeBrb((PBRB)brb);
            }
            ReleaseProfile(&p);
        }
        // A remote close can race the local BRB; the indication requested
        // CloseNow, so a failed duplicate close does not require a reopen.
        if (Disconnected(owner)) status = STATUS_SUCCESS;
    }
    WdfWaitLockAcquire(s->State, NULL);
    if (!NT_SUCCESS(status)) s->Quarantined = TRUE;
    s->Owner = NULL;
    s->Channel = NULL;
    s->Address = 0;
    s->Closing = FALSE;
    WdfWaitLockRelease(s->State);
    WdfObjectDereference(owner);
    return NT_SUCCESS(status) ? serverStatus : status;
}

static NTSTATUS PrepareLocked(WDFDEVICE device, WDFFILEOBJECT file,
    const ROOTS_SCO_OPEN_REQUEST* request, ROOTS_SCO_CHANNEL_INFO* output, ULONG* packets)
{
    DEVICE_STATE* s = DeviceState(device);
    ROOTS_SCO_INFO caps = {0};
    NTSTATUS status;
    if (!s->Powered || s->Quarantined || s->Owner || s->ServerOwner ||
        FileState(file)->Attempted || FileState(file)->Closed)
        return STATUS_DEVICE_NOT_READY;
    FileState(file)->Attempted = TRUE;
    output->Stage = ROOTS_SCO_STAGE_QUERY;
    status = QuerySco(device, &caps);
    if (!NT_SUCCESS(status)) return status;
    output->SubmissionStatus = caps.SubmissionStatus;
    output->BrbStatus = caps.BrbStatus;
    output->BluetoothStatus = caps.BluetoothStatus;
    output->LowerStatusValid = TRUE;
    if (!NT_SUCCESS(caps.SubmissionStatus)) return caps.SubmissionStatus;
    if (!NT_SUCCESS(caps.BrbStatus)) return caps.BrbStatus;
    if (caps.BluetoothStatus != BTH_ERROR_SUCCESS) return STATUS_DEVICE_PROTOCOL_ERROR;
    if (!(caps.DataFormats & SCO_DATA_FORMAT_CVSD)) return STATUS_NOT_SUPPORTED;
    *packets = caps.PacketTypes & (request->Mode == ROOTS_SCO_MODE_SCO ? SCO_PACKETS :
        request->Mode == ROOTS_SCO_MODE_ESCO ? ESCO_PACKETS : SCO_PACKETS | ESCO_PACKETS);
    if (!caps.SupportsSco) *packets &= ~SCO_PACKETS;
    if (!caps.SupportsEsco) *packets &= ~ESCO_PACKETS;
    if (!*packets) return STATUS_NOT_SUPPORTED;
    output->TransferUnitMs = caps.TransferUnitMs;
    output->RequestedPackets = *packets;
    output->RequestedFormat = PCM_FORMAT;
    return STATUS_SUCCESS;
}

// Common outgoing and incoming connection qualification. The caller has
// Control held. Incoming parameters originate only from the registered
// selected-peer callback. Publish only after the lower operation succeeds.
static NTSTATUS OpenChannelLocked(WDFDEVICE device, WDFFILEOBJECT file,
    BTH_ADDR address, ULONG packets, BOOLEAN incoming, SCO_CHANNEL_HANDLE incomingHandle,
    ROOTS_SCO_CHANNEL_INFO* output)
{
    DEVICE_STATE* s = DeviceState(device);
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_OPEN_CHANNEL* brb;
    struct _BRB_SCO_GET_CHANNEL_INFO* info;
    NTSTATUS status, submitted;
    output->Stage = incoming ? ROOTS_SCO_STAGE_INCOMING : ROOTS_SCO_STAGE_OUTGOING;
    output->LowerStatusValid = FALSE;
    output->BluetoothStatus = 0xff;
    output->SubmissionStatus = output->BrbStatus = 0;
    output->RequestedPackets = packets;
    output->RequestedFormat = PCM_FORMAT;
    status = Profile(device, &p);
    if (!NT_SUCCESS(status)) return status;
    brb = (struct _BRB_SCO_OPEN_CHANNEL*)p.BthAllocateBrb(
        incoming ? BRB_SCO_OPEN_CHANNEL_RESPONSE : BRB_SCO_OPEN_CHANNEL, TAG);
    if (!brb) { ReleaseProfile(&p); return STATUS_INSUFFICIENT_RESOURCES; }
    brb->BtAddress = address;
    brb->TransmitBandwidth = 8000;
    brb->ReceiveBandwidth = 8000;
    brb->MaxLatency = 0xffff;
    brb->PacketType = (USHORT)packets;
    brb->ContentFormat = PCM_FORMAT;
    brb->Reserved = 0;
    brb->RetransmissionEffort = SCO_RETRANSMISSION_DONT_CARE;
    brb->ChannelFlags = SCO_CF_LINK_AUTHENTICATED | SCO_CF_LINK_ENCRYPTED;
    brb->CallbackFlags = SCO_CALLBACK_DISCONNECT;
    brb->Callback = ScoNotify;
    brb->CallbackContext = file;
    brb->ReferenceObject = WdfDeviceWdmGetDeviceObject(device);
    brb->ChannelHandle = incoming ? incomingHandle : NULL;
    if (incoming) brb->Response = SCO_CONNECT_RSP_RESPONSE_SUCCESS;
    InterlockedExchange(&FileState(file)->Disconnected, 0);
    WdfObjectReference(file);
    submitted = Submit(device, (PBRB)brb, sizeof(*brb), 15000);
    SetLowerResult(output, submitted, &brb->Hdr);
    status = Result(submitted, &brb->Hdr);
    if (NT_SUCCESS(status) && !brb->ChannelHandle) status = STATUS_DEVICE_PROTOCOL_ERROR;
    if (NT_SUCCESS(status)) {
        WdfWaitLockAcquire(s->State, NULL);
        s->Owner = file; s->Address = address; s->Channel = brb->ChannelHandle;
        s->Closing = TRUE;
        WdfWaitLockRelease(s->State);
    } else {
        if (status == STATUS_IO_TIMEOUT || status == STATUS_TIMEOUT) s->Quarantined = TRUE;
        WdfObjectDereference(file);
    }
    p.BthFreeBrb((PBRB)brb);
    if (!NT_SUCCESS(status)) { ReleaseProfile(&p); return status; }

    output->Stage = ROOTS_SCO_STAGE_CHANNEL_INFO;
    output->LowerStatusValid = FALSE;
    output->BluetoothStatus = 0xff;
    output->SubmissionStatus = output->BrbStatus = 0;
    info = (struct _BRB_SCO_GET_CHANNEL_INFO*)p.BthAllocateBrb(BRB_SCO_GET_CHANNEL_INFO, TAG);
    if (!info) status = STATUS_INSUFFICIENT_RESOURCES;
    else {
        info->BtAddress = s->Address; info->ChannelHandle = s->Channel;
        submitted = Submit(device, (PBRB)info, sizeof(*info), 5000);
        SetLowerResult(output, submitted, &info->Hdr);
        status = Result(submitted, &info->Hdr);
        if (NT_SUCCESS(status)) {
            output->LinkType = (ULONG)info->LinkType;
            output->PacketType = info->PacketType;
            output->ContentFormat = info->ContentFormat;
            output->TransmitBandwidth = info->TransmitBandwidth;
            output->ReceiveBandwidth = info->ReceiveBandwidth;
            output->MaxLatency = info->MaxLatency;
            if (info->ContentFormat != PCM_FORMAT || !(info->PacketType & packets) ||
                !(info->ChannelFlags & SCO_CF_LINK_ENCRYPTED))
                status = STATUS_NOT_SUPPORTED;
        }
        p.BthFreeBrb((PBRB)info);
    }
    ReleaseProfile(&p);
    if (Disconnected(file)) status = STATUS_DEVICE_NOT_CONNECTED;
    if (!NT_SUCCESS(status)) {
        (VOID)CloseLocked(device, file);
        return status;
    }
    WdfWaitLockAcquire(s->State, NULL);
    s->Closing = FALSE;
    WdfWaitLockRelease(s->State);
    output->Stage = ROOTS_SCO_STAGE_READY;
    return STATUS_SUCCESS;
}

static NTSTATUS OpenLocked(WDFDEVICE device, WDFFILEOBJECT file,
    const ROOTS_SCO_OPEN_REQUEST* request, ROOTS_SCO_CHANNEL_INFO* output)
{
    ULONG packets = 0;
    NTSTATUS status = PrepareLocked(device, file, request, output, &packets);
    if (!NT_SUCCESS(status)) return status;
    return OpenChannelLocked(device, file, request->RemoteAddress, packets, FALSE, NULL, output);
}

static NTSTATUS ArmLocked(WDFDEVICE device, WDFFILEOBJECT file,
    const ROOTS_SCO_OPEN_REQUEST* request, ROOTS_SCO_CHANNEL_INFO* output)
{
    DEVICE_STATE* s = DeviceState(device);
    FILE_STATE* f = FileState(file);
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_REGISTER_SERVER* brb;
    ULONG packets = 0;
    NTSTATUS status, submitted;
    status = PrepareLocked(device, file, request, output, &packets);
    if (!NT_SUCCESS(status)) return status;
    output->Stage = ROOTS_SCO_STAGE_REGISTER;
    output->LowerStatusValid = FALSE;
    output->BluetoothStatus = 0xff;
    output->SubmissionStatus = output->BrbStatus = 0;
    status = Profile(device, &p);
    if (!NT_SUCCESS(status)) return status;
    brb = (struct _BRB_SCO_REGISTER_SERVER*)p.BthAllocateBrb(BRB_SCO_REGISTER_SERVER, TAG);
    if (!brb) { ReleaseProfile(&p); return STATUS_INSUFFICIENT_RESOURCES; }
    f->IncomingAddress = request->RemoteAddress;
    f->IncomingHandle = NULL;
    InterlockedExchange(&f->Pending, 0);
    InterlockedExchange(&f->Indications, 0);
    brb->BtAddress = f->IncomingAddress;
    brb->Reserved = 0;
    brb->IndicationFlags = (packets & SCO_PACKETS ? SCO_INDICATION_SCO_REQUEST : 0) |
        (packets & ESCO_PACKETS ? SCO_INDICATION_ESCO_REQUEST : 0);
    brb->IndicationCallback = ScoIncoming;
    brb->IndicationCallbackContext = file;
    brb->ReferenceObject = WdfDeviceWdmGetDeviceObject(device);
    brb->ServerHandle = NULL;
    WdfObjectReference(file);
    InterlockedExchange(&f->Listening, 1);
    submitted = Submit(device, (PBRB)brb, sizeof(*brb), 5000);
    SetLowerResult(output, submitted, &brb->Hdr);
    status = Result(submitted, &brb->Hdr);
    if (NT_SUCCESS(status) && !brb->ServerHandle) status = STATUS_DEVICE_PROTOCOL_ERROR;
    if (NT_SUCCESS(status) || brb->ServerHandle ||
        status == STATUS_IO_TIMEOUT || status == STATUS_TIMEOUT ||
        status == STATUS_DEVICE_PROTOCOL_ERROR) {
        s->ServerOwner = file; s->Server = brb->ServerHandle;
        s->ServerPackets = packets; s->ServerTransferUnit = output->TransferUnitMs;
        if (!NT_SUCCESS(status)) {
            InterlockedExchange(&f->Listening, 0);
            s->Quarantined = TRUE;
        }
    } else {
        InterlockedExchange(&f->Listening, 0);
        WdfObjectDereference(file);
    }
    p.BthFreeBrb((PBRB)brb);
    ReleaseProfile(&p);
    if (!NT_SUCCESS(status)) return status;
    output->Stage = ROOTS_SCO_STAGE_WAITING;
    return STATUS_SUCCESS;
}

// Nonblocking while no indication is pending. Only one response per file.
// Registration is completed before RFCOMM negotiation so a phone that
// initiates audio during ringing is not missed. PCM I/O remains gated by
// the explicit application call session, not by registration itself.
static NTSTATUS PollLocked(WDFDEVICE device, WDFFILEOBJECT file, ROOTS_SCO_CHANNEL_INFO* output)
{
    DEVICE_STATE* s = DeviceState(device);
    FILE_STATE* f = FileState(file);
    ULONG packets;
    NTSTATUS status, unregisterStatus;
    if (!s->Powered || s->Quarantined || s->ServerOwner != file || !s->Server ||
        s->Owner || f->Closed) return STATUS_DEVICE_NOT_READY;
    output->Stage = ROOTS_SCO_STAGE_WAITING;
    output->TransferUnitMs = s->ServerTransferUnit;
    output->RequestedPackets = s->ServerPackets;
    output->RequestedFormat = PCM_FORMAT;
    output->Indications = (ULONG)InterlockedCompareExchange(&f->Indications, 0, 0);
    if (InterlockedCompareExchange(&f->Pending, 2, 1) != 1) return STATUS_SUCCESS;
    InterlockedExchange(&f->Listening, 0);
    output->IncomingLinkType = (ULONG)f->IncomingLinkType;
    packets = f->IncomingLinkType == ScoLinkType ? s->ServerPackets & SCO_PACKETS :
        f->IncomingLinkType == eScoLinkType ? s->ServerPackets & ESCO_PACKETS : 0;
    if (!packets) {
        // Only registered families should arrive. Unregister rather than
        // responding with parameters for an unsupported link.
        output->Stage = ROOTS_SCO_STAGE_INCOMING;
        (VOID)UnregisterLocked(device, file);
        return STATUS_NOT_SUPPORTED;
    }
    status = OpenChannelLocked(device, file, f->IncomingAddress, packets, TRUE, f->IncomingHandle, output);
    unregisterStatus = UnregisterLocked(device, file);
    if (NT_SUCCESS(status) && !NT_SUCCESS(unregisterStatus)) {
        (VOID)CloseLocked(device, file);
        output->Stage = ROOTS_SCO_STAGE_REGISTER;
        output->LowerStatusValid = FALSE;
        return unregisterStatus;
    }
    return status;
}

static NTSTATUS Transfer(WDFDEVICE device, WDFFILEOBJECT file, BOOLEAN read,
    PVOID buffer, ULONG bytes, ULONG* actual)
{
    DEVICE_STATE* s = DeviceState(device);
    SCO_CHANNEL_HANDLE channel;
    BTH_ADDR address;
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_TRANSFER* brb;
    NTSTATUS status;
    *actual = 0;
    if (!bytes || (bytes & 1) || bytes > ROOTS_SCO_MAX_PCM_BYTES)
        return STATUS_INVALID_BUFFER_SIZE;
    WdfWaitLockAcquire(s->State, NULL);
    if (!s->Owner || s->Owner != file || s->Closing || !s->Channel || Disconnected(file)) {
        WdfWaitLockRelease(s->State); return STATUS_DEVICE_NOT_CONNECTED;
    }
    if ((read && s->Reads >= 2) || (!read && s->Writes >= 1)) {
        WdfWaitLockRelease(s->State); return STATUS_DEVICE_BUSY;
    }
    if (!s->Reads && !s->Writes) KeClearEvent(&s->Drained);
    if (read) ++s->Reads; else ++s->Writes;
    channel = s->Channel;
    address = s->Address;
    WdfWaitLockRelease(s->State);
    status = Profile(device, &p);
    if (NT_SUCCESS(status)) {
        brb = (struct _BRB_SCO_TRANSFER*)p.BthAllocateBrb(BRB_SCO_TRANSFER, TAG);
        if (!brb) status = STATUS_INSUFFICIENT_RESOURCES;
        else {
            brb->BtAddress = address;
            brb->ChannelHandle = channel;
            brb->TransferFlags = read ? SCO_TRANSFER_DIRECTION_IN : SCO_TRANSFER_DIRECTION_OUT;
            brb->BufferSize = bytes;
            // METHOD_BUFFERED gives us a kernel system buffer. It remains
            // valid until the synchronous lower request has returned.
            brb->Buffer = buffer;
            brb->BufferMDL = NULL;
            status = Result(Submit(device, (PBRB)brb, sizeof(*brb), 1500), &brb->Hdr);
            if (NT_SUCCESS(status)) {
                if (brb->BufferSize > bytes || (brb->BufferSize & 1) ||
                    !brb->BufferSize || (!read && brb->BufferSize != bytes))
                    status = STATUS_DEVICE_DATA_ERROR;
                else *actual = brb->BufferSize;
            }
            p.BthFreeBrb((PBRB)brb);
        }
        ReleaseProfile(&p);
    }
    WdfWaitLockAcquire(s->State, NULL);
    if (read) --s->Reads; else --s->Writes;
    if (!s->Reads && !s->Writes) KeSetEvent(&s->Drained, IO_NO_INCREMENT, FALSE);
    WdfWaitLockRelease(s->State);
    return status;
}

VOID RootsControl(WDFQUEUE queue, WDFREQUEST request, size_t outLen, size_t inLen, ULONG code)
{
    WDFDEVICE device = WdfIoQueueGetDevice(queue);
    WDFFILEOBJECT file = WdfRequestGetFileObject(request);
    DEVICE_STATE* s = DeviceState(device);
    NTSTATUS status = STATUS_INVALID_DEVICE_REQUEST;
    ULONG_PTR done = 0;
    PVOID buffer = NULL;
    if (!file) goto finish;
    switch (code) {
    case IOCTL_ROOTS_SCO_QUERY:
        if (inLen || outLen < sizeof(ROOTS_SCO_INFO)) { status = STATUS_INVALID_BUFFER_SIZE; break; }
        status = WdfRequestRetrieveOutputBuffer(request, sizeof(ROOTS_SCO_INFO), &buffer, NULL);
        if (NT_SUCCESS(status)) {
            RtlZeroMemory(buffer, sizeof(ROOTS_SCO_INFO));
            status = QuerySco(device, (ROOTS_SCO_INFO*)buffer);
            if (NT_SUCCESS(status)) done = sizeof(ROOTS_SCO_INFO);
        }
        break;
    case IOCTL_ROOTS_SCO_OPEN:
    case IOCTL_ROOTS_SCO_ARM:
        if (inLen != sizeof(ROOTS_SCO_OPEN_REQUEST) || outLen < sizeof(ROOTS_SCO_CHANNEL_INFO)) {
            status = STATUS_INVALID_BUFFER_SIZE; break;
        } else {
            ROOTS_SCO_OPEN_REQUEST input;
            ROOTS_SCO_CHANNEL_INFO* output;
            status = WdfRequestRetrieveInputBuffer(request, sizeof(input), &buffer, NULL);
            if (!NT_SUCCESS(status)) break;
            RtlCopyMemory(&input, buffer, sizeof(input)); // shared buffered IOCTL
            if (input.Version != ROOTS_SCO_ABI || !input.RemoteAddress ||
                (input.RemoteAddress >> 48) || input.Mode > ROOTS_SCO_MODE_ESCO) {
                status = STATUS_INVALID_PARAMETER; break;
            }
            status = WdfRequestRetrieveOutputBuffer(request, sizeof(*output), (PVOID*)&output, NULL);
            if (!NT_SUCCESS(status)) break;
            RtlZeroMemory(output, sizeof(*output));
            output->Version = ROOTS_SCO_ABI; output->Size = sizeof(*output);
            WdfWaitLockAcquire(s->Control, NULL);
            output->Status = code == IOCTL_ROOTS_SCO_ARM ? ArmLocked(device, file, &input, output) :
                OpenLocked(device, file, &input, output);
            WdfWaitLockRelease(s->Control);
            status = STATUS_SUCCESS; done = sizeof(*output);
        }
        break;
    case IOCTL_ROOTS_SCO_POLL:
        if (inLen || outLen < sizeof(ROOTS_SCO_CHANNEL_INFO)) { status = STATUS_INVALID_BUFFER_SIZE; break; }
        status = WdfRequestRetrieveOutputBuffer(request, sizeof(ROOTS_SCO_CHANNEL_INFO), &buffer, NULL);
        if (NT_SUCCESS(status)) {
            ROOTS_SCO_CHANNEL_INFO* output = (ROOTS_SCO_CHANNEL_INFO*)buffer;
            RtlZeroMemory(output, sizeof(*output));
            output->Version = ROOTS_SCO_ABI; output->Size = sizeof(*output);
            WdfWaitLockAcquire(s->Control, NULL);
            output->Status = PollLocked(device, file, output);
            WdfWaitLockRelease(s->Control);
            status = STATUS_SUCCESS; done = sizeof(*output);
        }
        break;
    case IOCTL_ROOTS_SCO_CLOSE:
        if (inLen || outLen) { status = STATUS_INVALID_BUFFER_SIZE; break; }
        WdfWaitLockAcquire(s->Control, NULL);
        status = CloseLocked(device, file);
        WdfWaitLockRelease(s->Control);
        break;
    case IOCTL_ROOTS_SCO_READ:
    case IOCTL_ROOTS_SCO_WRITE:
        {
            BOOLEAN read = (code == IOCTL_ROOTS_SCO_READ);
            size_t len = read ? outLen : inLen;
            ULONG actual = 0;
            if ((read ? inLen : outLen) || !len || (len & 1) || len > ROOTS_SCO_MAX_PCM_BYTES) {
                status = STATUS_INVALID_BUFFER_SIZE; break;
            }
            status = read ? WdfRequestRetrieveOutputBuffer(request, len, &buffer, NULL) :
                WdfRequestRetrieveInputBuffer(request, len, &buffer, NULL);
            if (NT_SUCCESS(status)) {
                // Do not disclose uninitialized kernel bytes if a radio
                // supplies fewer samples than expected.
                if (read) RtlZeroMemory(buffer, len);
                status = Transfer(device, file, read, buffer, (ULONG)len, &actual);
                if (NT_SUCCESS(status) && read) done = actual;
            }
        }
        break;
    }
finish:
    WdfRequestCompleteWithInformation(request, status, NT_SUCCESS(status) ? done : 0);
}
VOID RootsCleanup(WDFFILEOBJECT file)
{
    WDFDEVICE device = WdfFileObjectGetDevice(file);
    DEVICE_STATE* s = DeviceState(device);
    WdfWaitLockAcquire(s->Control, NULL);
    FileState(file)->Closed = TRUE;
    (VOID)CloseLocked(device, file);
    WdfWaitLockRelease(s->Control);
}
NTSTATUS RootsD0Entry(WDFDEVICE device, WDF_POWER_DEVICE_STATE previous)
{
    DEVICE_STATE* s = DeviceState(device);
    UNREFERENCED_PARAMETER(previous);
    WdfWaitLockAcquire(s->Control, NULL);
    s->Powered = TRUE;
    WdfWaitLockRelease(s->Control);
    return STATUS_SUCCESS;
}
NTSTATUS RootsD0Exit(WDFDEVICE device, WDF_POWER_DEVICE_STATE target)
{
    DEVICE_STATE* s = DeviceState(device);
    UNREFERENCED_PARAMETER(target);
    WdfWaitLockAcquire(s->Control, NULL);
    s->Powered = FALSE;
    (VOID)CloseLocked(device, NULL);
    WdfWaitLockRelease(s->Control);
    return STATUS_SUCCESS;
}
NTSTATUS RootsAdd(WDFDRIVER driver, PWDFDEVICE_INIT init)
{
    WDFDEVICE device;
    DEVICE_STATE* s;
    WDF_IO_QUEUE_CONFIG queue;
    WDF_OBJECT_ATTRIBUTES attributes, locks, fileAttrs;
    WDF_FILEOBJECT_CONFIG fileConfig;
    WDF_PNPPOWER_EVENT_CALLBACKS power;
    NTSTATUS status;
    UNREFERENCED_PARAMETER(driver);
    WdfDeviceInitSetDeviceType(init, FILE_DEVICE_UNKNOWN);
    WdfDeviceInitSetExclusive(init, TRUE);
    WDF_FILEOBJECT_CONFIG_INIT(&fileConfig, WDF_NO_EVENT_CALLBACK, WDF_NO_EVENT_CALLBACK, RootsCleanup);
    WDF_OBJECT_ATTRIBUTES_INIT_CONTEXT_TYPE(&fileAttrs, FILE_STATE);
    fileAttrs.ExecutionLevel = WdfExecutionLevelPassive;
    fileAttrs.SynchronizationScope = WdfSynchronizationScopeNone;
    WdfDeviceInitSetFileObjectConfig(init, &fileConfig, &fileAttrs);
    WDF_PNPPOWER_EVENT_CALLBACKS_INIT(&power);
    power.EvtDeviceD0Entry = RootsD0Entry;
    power.EvtDeviceD0Exit = RootsD0Exit;
    WdfDeviceInitSetPnpPowerEventCallbacks(init, &power);
    WDF_OBJECT_ATTRIBUTES_INIT_CONTEXT_TYPE(&attributes, DEVICE_STATE);
    attributes.ExecutionLevel = WdfExecutionLevelPassive;
    attributes.SynchronizationScope = WdfSynchronizationScopeNone;
    status = WdfDeviceCreate(&init, &attributes, &device);
    if (!NT_SUCCESS(status)) return status;
    s = DeviceState(device);
    KeInitializeEvent(&s->Drained, NotificationEvent, TRUE);
    WDF_OBJECT_ATTRIBUTES_INIT(&locks);
    locks.ParentObject = device;
    status = WdfWaitLockCreate(&locks, &s->Control);
    if (!NT_SUCCESS(status)) return status;
    status = WdfWaitLockCreate(&locks, &s->State);
    if (!NT_SUCCESS(status)) return status;
    status = WdfDeviceCreateDeviceInterface(device, &ROOTS_BT_INTERFACE, NULL);
    if (!NT_SUCCESS(status)) return status;
    WDF_IO_QUEUE_CONFIG_INIT_DEFAULT_QUEUE(&queue, WdfIoQueueDispatchParallel);
    queue.Settings.Parallel.NumberOfPresentedRequests = 8;
    queue.EvtIoDeviceControl = RootsControl;
    queue.PowerManaged = WdfTrue;
    WDF_OBJECT_ATTRIBUTES_INIT(&attributes);
    attributes.ExecutionLevel = WdfExecutionLevelPassive;
    attributes.SynchronizationScope = WdfSynchronizationScopeNone;
    return WdfIoQueueCreate(device, &queue, &attributes, WDF_NO_HANDLE);
}
NTSTATUS DriverEntry(PDRIVER_OBJECT driverObject, PUNICODE_STRING registryPath)
{
    WDF_DRIVER_CONFIG config;
    WDF_DRIVER_CONFIG_INIT(&config, RootsAdd);
    return WdfDriverCreate(driverObject, registryPath, WDF_NO_OBJECT_ATTRIBUTES,
        &config, WDF_NO_HANDLE);
}
