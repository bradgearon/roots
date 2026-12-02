// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
// SDP data element encoding is network byte order, independent of Windows.
#pragma once
#include <cstdint>
#include <vector>
#include <stdexcept>

namespace roots::hfp {
inline std::vector<std::uint8_t> serviceRecord(std::uint8_t channel,std::uint16_t version=0x0105,std::uint16_t features=0){
    if(channel<1||channel>30)throw std::invalid_argument("Invalid RFCOMM channel");
    // CVSD only; profile version and supported features come from HF config.
    if((version!=0x0105&&version!=0x0106)||(features&~0x0010u))
        throw std::invalid_argument("Unsupported HF SDP configuration");
    // 0x35: sequence with 8-bit byte count; 0x19: UUID16; 0x09: UINT16.
    std::vector<std::uint8_t> record{
        0x35,0x00,                          // complete attribute sequence
        0x09,0x00,0x01, 0x35,0x06,          // ServiceClassIDList
            0x19,0x11,0x1e, 0x19,0x12,0x03, // Handsfree, Generic Audio
        0x09,0x00,0x04, 0x35,0x0c,          // ProtocolDescriptorList
            0x35,0x03,0x19,0x01,0x00,       // L2CAP
            0x35,0x05,0x19,0x00,0x03,0x08,channel, // RFCOMM channel
        0x09,0x00,0x05, 0x35,0x03,0x19,0x10,0x02, // PublicBrowseGroup
        0x09,0x00,0x06, 0x35,0x09,          // LanguageBaseAttributeIDList
            0x09,0x65,0x6e, 0x09,0x00,0x6a, 0x09,0x01,0x00,
        0x09,0x00,0x09, 0x35,0x08,          // BluetoothProfileDescriptorList
            0x35,0x06,0x19,0x11,0x1e,0x09,static_cast<std::uint8_t>(version>>8),static_cast<std::uint8_t>(version),
        0x09,0x01,0x00, 0x25,0x10,          // ServiceName (UTF-8, 16 bytes)
            'R','o','o','t','s',' ','H','a','n','d','s','-','F','r','e','e',
        0x09,0x03,0x11,0x09,static_cast<std::uint8_t>(features>>8),static_cast<std::uint8_t>(features) // SupportedFeatures
    };
    record[1]=static_cast<std::uint8_t>(record.size()-2);
    return record;
}
} // namespace roots::hfp
