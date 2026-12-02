// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// Experimental, read-only profile-driver qualification. No filter, audio
// connection, SDP HFP advertisement, persistent callbacks or arbitrary BRBs.
#include <ntddk.h>
#include <wdf.h>
#include <bthdef.h>
#include <bthioctl.h>
#include <bthddi.h>
#include <initguid.h>
#include <bthguid.h>
#include "../protocol.h"

DRIVER_INITIALIZE DriverEntry;
EVT_WDF_DRIVER_DEVICE_ADD RootsAdd;
EVT_WDF_IO_QUEUE_IO_DEVICE_CONTROL RootsControl;

static NTSTATUS QuerySco(WDFDEVICE device, ROOTS_SCO_INFO* result)
{
    BTH_PROFILE_DRIVER_INTERFACE profile = {0};
    struct _BRB_SCO_GET_SYSTEM_INFO* brb;
    WDF_MEMORY_DESCRIPTOR arg;
    WDF_REQUEST_SEND_OPTIONS options;
    NTSTATUS status;
    // Transient interface reference, held only for this synchronous query.
    status = WdfFdoQueryForInterface(device, &GUID_BTHDDI_PROFILE_DRIVER_INTERFACE,
        (PINTERFACE)&profile, (USHORT)sizeof(profile),
        BTHDDI_PROFILE_DRIVER_INTERFACE_VERSION_FOR_QI, NULL);
    if (!NT_SUCCESS(status)) return status;
    if (!profile.BthAllocateBrb || !profile.BthFreeBrb) {
        status = STATUS_NOT_SUPPORTED;
        goto release;
    }
    brb = (struct _BRB_SCO_GET_SYSTEM_INFO*)profile.BthAllocateBrb(
        BRB_SCO_GET_SYSTEM_INFO, 'ScRR');
    if (!brb) {
        status = STATUS_INSUFFICIENT_RESOURCES;
        goto release;
    }
    WDF_MEMORY_DESCRIPTOR_INIT_BUFFER(&arg, brb, sizeof(*brb));
    WDF_REQUEST_SEND_OPTIONS_INIT(&options, WDF_REQUEST_SEND_OPTION_TIMEOUT);
    WDF_REQUEST_SEND_OPTIONS_SET_TIMEOUT(&options, WDF_REL_TIMEOUT_IN_MS(5000));
    status = WdfIoTargetSendInternalIoctlOthersSynchronously(
        WdfDeviceGetIoTarget(device), NULL, IOCTL_INTERNAL_BTH_SUBMIT_BRB,
        &arg, NULL, NULL, &options, NULL);
    result->SubmissionStatus = status;
    result->BrbStatus = brb->Hdr.Status;
    result->BluetoothStatus = brb->Hdr.BtStatus;
    if (NT_SUCCESS(status) && NT_SUCCESS(brb->Hdr.Status) &&
        brb->Hdr.BtStatus == BTH_ERROR_SUCCESS) {
        result->Features = brb->Features;
        result->MaxChannels = brb->MaxChannels;
        result->TransferUnitMs = brb->TransferUnit;
        result->PacketTypes = brb->PacketTypes;
        result->DataFormats = brb->DataFormats;
        result->SupportsSco = (brb->Features & SCO_FEATURE_SCO_LINKS) != 0;
        result->SupportsEsco = (brb->Features & SCO_FEATURE_ESCO_LINKS) != 0;
    }
    // Return diagnostic statuses even if the radio declined this BRB.
    profile.BthFreeBrb((PBRB)brb);
    status = STATUS_SUCCESS;
release:
    if (profile.Interface.InterfaceDereference)
        profile.Interface.InterfaceDereference(profile.Interface.Context);
    return status;
}

VOID RootsControl(WDFQUEUE queue, WDFREQUEST request, size_t outputLength,
    size_t inputLength, ULONG code)
{
    ROOTS_SCO_INFO* result;
    NTSTATUS status;
    if (code != IOCTL_ROOTS_SCO_QUERY || inputLength != 0) {
        WdfRequestComplete(request, STATUS_INVALID_DEVICE_REQUEST);
        return;
    }
    if (outputLength < sizeof(ROOTS_SCO_INFO)) {
        WdfRequestComplete(request, STATUS_BUFFER_TOO_SMALL);
        return;
    }
    status = WdfRequestRetrieveOutputBuffer(request, sizeof(*result),
        (PVOID*)&result, NULL);
    if (!NT_SUCCESS(status)) {
        WdfRequestComplete(request, status);
        return;
    }
    RtlZeroMemory(result, sizeof(*result));
    result->Version = ROOTS_SCO_ABI;
    result->Size = sizeof(*result);
    status = QuerySco(WdfIoQueueGetDevice(queue), result);
    WdfRequestCompleteWithInformation(request, status,
        NT_SUCCESS(status) ? sizeof(*result) : 0);
}

NTSTATUS RootsAdd(WDFDRIVER driver, PWDFDEVICE_INIT init)
{
    WDFDEVICE device;
    WDF_IO_QUEUE_CONFIG queue;
    WDF_OBJECT_ATTRIBUTES attributes;
    NTSTATUS status;
    UNREFERENCED_PARAMETER(driver);
    WdfDeviceInitSetDeviceType(init, FILE_DEVICE_UNKNOWN);
    status = WdfDeviceCreate(&init, WDF_NO_OBJECT_ATTRIBUTES, &device);
    if (!NT_SUCCESS(status)) return status;
    status = WdfDeviceCreateDeviceInterface(device, &ROOTS_BT_INTERFACE, NULL);
    if (!NT_SUCCESS(status)) return status;
    WDF_IO_QUEUE_CONFIG_INIT_DEFAULT_QUEUE(&queue, WdfIoQueueDispatchSequential);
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
