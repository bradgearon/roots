// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#include <bluetoothapis.h>
#include <setupapi.h>
#include <cstdio>
#include <cwchar>
#include <vector>
#include "protocol.h"

static int error(const wchar_t* action, DWORD code) {
    std::fwprintf(stderr,L"%ls failed: Win32 %lu (0x%08lX)\n",action,code,code);
    return 1;
}

static DWORD enable_load_privilege() {
    HANDLE token{};
    if (!OpenProcessToken(GetCurrentProcess(),TOKEN_ADJUST_PRIVILEGES|TOKEN_QUERY,&token))
        return GetLastError();
    TOKEN_PRIVILEGES p{};
    p.PrivilegeCount=1;
    DWORD status=ERROR_SUCCESS;
    if (!LookupPrivilegeValueW(nullptr,L"SeLoadDriverPrivilege",&p.Privileges[0].Luid))
        status=GetLastError();
    else {
        TOKEN_ELEVATION elevation{};
        DWORD returned=0;
        if (!GetTokenInformation(token,TokenElevation,&elevation,sizeof(elevation),&returned)) {
            status=GetLastError();
            CloseHandle(token);
            return status;
        }
        if (!elevation.TokenIsElevated) {
            CloseHandle(token);
            return ERROR_ELEVATION_REQUIRED;
        }
        p.Privileges[0].Attributes=SE_PRIVILEGE_ENABLED;
        SetLastError(ERROR_SUCCESS);
        if (!AdjustTokenPrivileges(token,FALSE,&p,0,nullptr,nullptr))
            status=GetLastError();
        else status=GetLastError(); // ERROR_NOT_ALL_ASSIGNED is a failure.
        if(status==ERROR_SUCCESS) {
            PRIVILEGE_SET required{};
            required.PrivilegeCount=1;
            required.Control=PRIVILEGE_SET_ALL_NECESSARY;
            required.Privilege[0]=p.Privileges[0];
            BOOL enabled=FALSE;
            if(!PrivilegeCheck(token,&required,&enabled)) status=GetLastError();
            else if(!enabled) status=ERROR_PRIVILEGE_NOT_HELD;
        }
    }
    CloseHandle(token);
    return status;
}

static int provision(bool enabled) {
    // Enable and verify the documented privilege before opening any radio
    // handles. Use the Windows Bluetooth API's default-radio path, as in
    // Microsoft's bthecho installer, after ensuring there is only one radio.
    DWORD status=enable_load_privilege();
    if(status!=ERROR_SUCCESS) return error(L"Enable SeLoadDriverPrivilege (administrator required)",status);
    std::wprintf(L"Elevated process; SeLoadDriverPrivilege verified enabled.\n");
    // Refuse ambiguity: do not provision the wrong radio on a multi-radio PC.
    BLUETOOTH_FIND_RADIO_PARAMS params{sizeof(params)};
    HANDLE radio{},other{};
    HBLUETOOTH_RADIO_FIND find=BluetoothFindFirstRadio(&params,&radio);
    if (!find) return error(L"BluetoothFindFirstRadio",GetLastError());
    BOOL more=BluetoothFindNextRadio(find,&other);
    DWORD enumeration=more?ERROR_SUCCESS:GetLastError();
    BluetoothFindRadioClose(find);
    if(more) {
        CloseHandle(other); CloseHandle(radio);
        std::fwprintf(stderr,L"Multiple radios detected; explicit radio selection is not implemented.\n");
        return 1;
    }
    if(enumeration!=ERROR_NO_MORE_ITEMS) {
        CloseHandle(radio); return error(L"BluetoothFindNextRadio",enumeration);
    }
    CloseHandle(radio);
    BLUETOOTH_LOCAL_SERVICE_INFO info{};
    info.Enabled=enabled?TRUE:FALSE;
    wcscpy_s(info.szName,L"Roots SCO Qualification");
    // Zero remote address: custom service PDO, not a phone-specific HFP service.
    status=BluetoothSetLocalServiceInfo(nullptr,&ROOTS_BT_SERVICE,0,&info);
    if(status!=ERROR_SUCCESS) {
        if(status==ERROR_PRIVILEGE_NOT_HELD)
            std::fwprintf(stderr,L"Bluetooth stack rejected the local service request despite the verified process privilege. Do not modify account privilege policy; check the radio/service installation and report this status.\n");
        return error(L"BluetoothSetLocalServiceInfo (default radio)",status);
    }
    std::wprintf(L"Custom Roots diagnostic service %ls. No HFP/SCO channel opened.\n",
        enabled?L"enabled":L"disabled");
    return 0;
}

static int query() {
    HDEVINFO devices=SetupDiGetClassDevsW(&ROOTS_BT_INTERFACE,nullptr,nullptr,
        DIGCF_DEVICEINTERFACE|DIGCF_PRESENT);
    if(devices==INVALID_HANDLE_VALUE) return error(L"SetupDiGetClassDevs",GetLastError());
    int found=0,ok=0;
    for(DWORD i=0;;++i) {
        SP_DEVICE_INTERFACE_DATA iface{};
        iface.cbSize=sizeof(iface);
        if(!SetupDiEnumDeviceInterfaces(devices,nullptr,&ROOTS_BT_INTERFACE,i,&iface)) {
            DWORD code=GetLastError();
            if(code!=ERROR_NO_MORE_ITEMS) {SetupDiDestroyDeviceInfoList(devices);return error(L"Enumerate interfaces",code);}
            break;
        }
        ++found;
        DWORD bytes=0;
        SetupDiGetDeviceInterfaceDetailW(devices,&iface,nullptr,0,&bytes,nullptr);
        if(bytes<sizeof(SP_DEVICE_INTERFACE_DETAIL_DATA_W)||bytes>65536) continue;
        std::vector<BYTE> buffer(bytes);
        auto detail=reinterpret_cast<SP_DEVICE_INTERFACE_DETAIL_DATA_W*>(buffer.data());
        detail->cbSize=sizeof(*detail);
        if(!SetupDiGetDeviceInterfaceDetailW(devices,&iface,detail,bytes,nullptr,nullptr)) continue;
        HANDLE h=CreateFileW(detail->DevicePath,GENERIC_READ,FILE_SHARE_READ|FILE_SHARE_WRITE,
            nullptr,OPEN_EXISTING,0,nullptr);
        if(h==INVALID_HANDLE_VALUE) {error(L"Open Roots profile interface",GetLastError());continue;}
        ROOTS_SCO_INFO info{};
        DWORD returned=0;
        BOOL success=DeviceIoControl(h,IOCTL_ROOTS_SCO_QUERY,nullptr,0,&info,sizeof(info),&returned,nullptr);
        DWORD code=success?ERROR_SUCCESS:GetLastError();
        CloseHandle(h);
        if(!success) {error(L"Query SCO capabilities",code);continue;}
        if(returned!=sizeof(info)||info.Version!=ROOTS_SCO_ABI||info.Size!=sizeof(info)) {
            std::fwprintf(stderr,L"Unexpected driver ABI.\n");continue;
        }
        std::wprintf(L"Interface %lu: submit=0x%08lX BRB=0x%08lX BT=0x%lX\n",
            i,static_cast<ULONG>(info.SubmissionStatus),static_cast<ULONG>(info.BrbStatus),info.BluetoothStatus);
        if(info.SubmissionStatus<0||info.BrbStatus<0||info.BluetoothStatus!=0) continue;
        std::wprintf(L"SCO=%lu eSCO=%lu features=0x%lX max_channels=%lu transfer_unit_ms=%lu packet_types=0x%lX formats=0x%lX\n",
            info.SupportsSco,info.SupportsEsco,info.Features,info.MaxChannels,info.TransferUnitMs,
            info.PacketTypes,info.DataFormats);
        ++ok;
    }
    SetupDiDestroyDeviceInfoList(devices);
    if(!found) std::fwprintf(stderr,L"No present Roots profile interface. Provision a signed driver on a test system first.\n");
    return found>0&&found==ok?0:1;
}

int wmain(int argc,wchar_t** argv) {
    if(argc==2&&wcscmp(argv[1],L"--query")==0) return query();
    if(argc==2&&wcscmp(argv[1],L"--provision")==0) return provision(true);
    if(argc==2&&wcscmp(argv[1],L"--disable")==0) return provision(false);
    std::wprintf(L"roots-bt-probe --query | --provision | --disable\n"
        L"Read-only radio qualification; no calls or audio. Provision/disable require elevated access.\n");
    return argc==1?0:2;
}
