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

// Stream ABI: one authorized, exclusive handle; no user supplied kernel
// addresses, arbitrary BRB types, arbitrary codec settings or channel handles.
#define IOCTL_ROOTS_SCO_OPEN CTL_CODE(FILE_DEVICE_UNKNOWN, 0x801, METHOD_BUFFERED, FILE_READ_ACCESS|FILE_WRITE_ACCESS)
#define IOCTL_ROOTS_SCO_CLOSE CTL_CODE(FILE_DEVICE_UNKNOWN, 0x802, METHOD_BUFFERED, FILE_READ_ACCESS|FILE_WRITE_ACCESS)
#define IOCTL_ROOTS_SCO_READ CTL_CODE(FILE_DEVICE_UNKNOWN, 0x803, METHOD_BUFFERED, FILE_READ_ACCESS)
#define IOCTL_ROOTS_SCO_WRITE CTL_CODE(FILE_DEVICE_UNKNOWN, 0x804, METHOD_BUFFERED, FILE_WRITE_ACCESS)
#define ROOTS_SCO_MODE_AUTO 0u
#define ROOTS_SCO_MODE_SCO 1u
#define ROOTS_SCO_MODE_ESCO 2u
#define ROOTS_SCO_MAX_PCM_BYTES 1280u
#define ROOTS_SCO_PCM_RATE 8000u
typedef struct _ROOTS_SCO_OPEN_REQUEST {
    ULONGLONG RemoteAddress;
    ULONG Version;
    ULONG Mode;
} ROOTS_SCO_OPEN_REQUEST;
typedef struct _ROOTS_SCO_CHANNEL_INFO {
    ULONG Version;
    ULONG Size;
    LONG Status;          // operation status (not IOCTL transport status)
    ULONG BluetoothStatus;
    ULONG Stage;          // 1=query radio, 2=open, 3=query channel, 4=ready
    ULONG LinkType;
    ULONG PacketType;
    ULONG ContentFormat;
    ULONG TransmitBandwidth;
    ULONG ReceiveBandwidth;
    ULONG TransferUnitMs;
    ULONG MaxLatency;
} ROOTS_SCO_CHANNEL_INFO;
