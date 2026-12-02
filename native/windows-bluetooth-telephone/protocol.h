// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#pragma once
// Include the platform's Windows/WDK types and IOCTL macros first.
// This is a private, versioned, pointer-free diagnostic contract.
#include <guiddef.h>
static const GUID ROOTS_BT_SERVICE = {0x593ad0a5,0x58d4,0x47a5,{0x8d,0x22,0x38,0x0a,0xc4,0x67,0x51,0x71}};
static const GUID ROOTS_BT_INTERFACE = {0x975133db,0xe6a7,0x4889,{0x9f,0xf7,0xb6,0x3d,0xef,0x81,0x02,0x66}};
#define IOCTL_ROOTS_SCO_QUERY CTL_CODE(FILE_DEVICE_UNKNOWN, 0x800, METHOD_BUFFERED, FILE_READ_ACCESS)
#define ROOTS_SCO_ABI 1u
typedef struct _ROOTS_SCO_INFO {
    ULONG Version;
    ULONG Size;
    LONG SubmissionStatus;
    LONG BrbStatus;
    ULONG BluetoothStatus;
    ULONG Features;
    ULONG MaxChannels;
    ULONG TransferUnitMs;
    ULONG PacketTypes;
    ULONG DataFormats;
    ULONG SupportsSco;
    ULONG SupportsEsco;
} ROOTS_SCO_INFO;
