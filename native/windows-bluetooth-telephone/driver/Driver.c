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

static BOOLEAN Disconnected(WDFFILEOBJECT file)
{
    return InterlockedCompareExchange(&FileState(file)->Disconnected, 0, 0) != 0;
}

// Called with Control held. Never hold State across a BRB or wait. A failed
// close quarantines this device instance rather than opening a second channel.
static NTSTATUS CloseLocked(WDFDEVICE device, WDFFILEOBJECT expected)
{
    DEVICE_STATE* s = DeviceState(device);
    WDFFILEOBJECT owner;
    SCO_CHANNEL_HANDLE channel;
    BTH_ADDR address;
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_CLOSE_CHANNEL* brb;
    NTSTATUS status = STATUS_SUCCESS;
    WdfWaitLockAcquire(s->State, NULL);
    owner = s->Owner;
    if (!owner) { WdfWaitLockRelease(s->State); return STATUS_SUCCESS; }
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
    return status;
}

static NTSTATUS OpenLocked(WDFDEVICE device, WDFFILEOBJECT file,
    const ROOTS_SCO_OPEN_REQUEST* request, ROOTS_SCO_CHANNEL_INFO* output)
{
    DEVICE_STATE* s = DeviceState(device);
    ROOTS_SCO_INFO caps = {0};
    BTH_PROFILE_DRIVER_INTERFACE p;
    struct _BRB_SCO_OPEN_CHANNEL* brb;
    struct _BRB_SCO_GET_CHANNEL_INFO* info;
    NTSTATUS status;
    ULONG packets;
    if (!s->Powered || s->Quarantined || s->Owner || FileState(file)->Attempted || FileState(file)->Closed)
        return STATUS_DEVICE_NOT_READY;
    FileState(file)->Attempted = TRUE;
    output->Stage = 1;
    status = QuerySco(device, &caps);
    if (!NT_SUCCESS(status)) return status;
    output->BluetoothStatus = caps.BluetoothStatus;
    if (!NT_SUCCESS(caps.SubmissionStatus)) return caps.SubmissionStatus;
    if (!NT_SUCCESS(caps.BrbStatus)) return caps.BrbStatus;
    if (caps.BluetoothStatus != BTH_ERROR_SUCCESS) return STATUS_DEVICE_PROTOCOL_ERROR;
    if (!(caps.DataFormats & SCO_DATA_FORMAT_CVSD)) return STATUS_NOT_SUPPORTED;
    packets = caps.PacketTypes & (request->Mode == ROOTS_SCO_MODE_SCO ? SCO_PACKETS :
        request->Mode == ROOTS_SCO_MODE_ESCO ? ESCO_PACKETS : SCO_PACKETS | ESCO_PACKETS);
    if (!caps.SupportsSco) packets &= ~SCO_PACKETS;
    if (!caps.SupportsEsco) packets &= ~ESCO_PACKETS;
    if (!packets) return STATUS_NOT_SUPPORTED;
    output->TransferUnitMs = caps.TransferUnitMs;
    status = Profile(device, &p);
    if (!NT_SUCCESS(status)) return status;
    output->Stage = 2;
    brb = (struct _BRB_SCO_OPEN_CHANNEL*)p.BthAllocateBrb(BRB_SCO_OPEN_CHANNEL, TAG);
    if (!brb) { ReleaseProfile(&p); return STATUS_INSUFFICIENT_RESOURCES; }
    brb->BtAddress = request->RemoteAddress;
    // CVSD radio bandwidth is 8000 octets/s. The requested host voice
    // format is signed linear PCM16, 8 kHz mono; verify host behavior.
    brb->TransmitBandwidth = 8000;
    brb->ReceiveBandwidth = 8000;
    brb->MaxLatency = 0xffff;
    brb->PacketType = (USHORT)packets;
    brb->ContentFormat = PCM_FORMAT;
    brb->RetransmissionEffort = SCO_RETRANSMISSION_DONT_CARE;
    brb->ChannelFlags = SCO_CF_LINK_AUTHENTICATED | SCO_CF_LINK_ENCRYPTED;
    brb->CallbackFlags = SCO_CALLBACK_DISCONNECT;
    brb->Callback = ScoNotify;
    brb->CallbackContext = file;
    brb->ReferenceObject = WdfDeviceWdmGetDeviceObject(device);
    InterlockedExchange(&FileState(file)->Disconnected, 0);
    // Keep a separate framework reference from the lower stack's callback
    // references. Publish only when the open request has actually completed.
    WdfObjectReference(file);
    status = Result(Submit(device, (PBRB)brb, sizeof(*brb), 15000), &brb->Hdr);
    output->BluetoothStatus = brb->Hdr.BtStatus;
    if (NT_SUCCESS(status) && !brb->ChannelHandle) status = STATUS_DEVICE_PROTOCOL_ERROR;
    if (NT_SUCCESS(status)) {
        WdfWaitLockAcquire(s->State, NULL);
        s->Owner = file;
        s->Address = brb->BtAddress;
        s->Channel = brb->ChannelHandle;
        s->Closing = TRUE; // no transfers before negotiated settings verified
        WdfWaitLockRelease(s->State);
    } else {
        // Never retry blindly after a timed-out/ambiguous open.
        if (status == STATUS_IO_TIMEOUT || status == STATUS_TIMEOUT) s->Quarantined = TRUE;
        WdfObjectDereference(file);
    }
    p.BthFreeBrb((PBRB)brb);
    if (!NT_SUCCESS(status)) { ReleaseProfile(&p); return status; }

    output->Stage = 3;
    info = (struct _BRB_SCO_GET_CHANNEL_INFO*)p.BthAllocateBrb(BRB_SCO_GET_CHANNEL_INFO, TAG);
    if (!info) status = STATUS_INSUFFICIENT_RESOURCES;
    else {
        info->BtAddress = s->Address;
        info->ChannelHandle = s->Channel;
        status = Result(Submit(device, (PBRB)info, sizeof(*info), 5000), &info->Hdr);
        output->BluetoothStatus = info->Hdr.BtStatus;
        if (NT_SUCCESS(status)) {
            output->LinkType = (ULONG)info->LinkType;
            output->PacketType = info->PacketType;
            output->ContentFormat = info->ContentFormat;
            output->TransmitBandwidth = info->TransmitBandwidth;
            output->ReceiveBandwidth = info->ReceiveBandwidth;
            output->MaxLatency = info->MaxLatency;
            if (info->ContentFormat != PCM_FORMAT ||
                !(info->PacketType & packets) ||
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
    output->Stage = 4;
    return STATUS_SUCCESS;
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
            output->Status = OpenLocked(device, file, &input, output);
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
