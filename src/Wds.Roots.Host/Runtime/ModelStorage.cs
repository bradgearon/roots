using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

namespace Wds.Roots.Host.Runtime;

internal enum ModelMedium { Unknown, Rotational, Ssd, Nvme, Remote, Mixed }

// Probe the opened file's resolved volume, not its drive letter (junctions and mount points
// can cross physical devices). No WMI process, write access, elevation or guessed disk speed.
internal static class ModelStorage
{
    const uint QueryProperty=0x002D1400, DiskExtents=0x00560000;
    const uint Share=7, OpenExisting=3;
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,ExactSpelling=true,SetLastError=true)]
    static extern uint GetFinalPathNameByHandleW(SafeFileHandle file,StringBuilder path,uint length,uint flags);
    [DllImport("kernel32.dll",CharSet=CharSet.Unicode,ExactSpelling=true,SetLastError=true)]
    static extern SafeFileHandle CreateFileW(string name,uint access,uint share,IntPtr security,uint disposition,uint flags,IntPtr template);
    [DllImport("kernel32.dll",SetLastError=true)]
    [return:MarshalAs(UnmanagedType.Bool)]
    static extern bool DeviceIoControl(SafeFileHandle device,uint code,byte[]? input,uint inSize,[Out] byte[] output,uint outSize,out uint returned,IntPtr overlapped);
    static SafeFileHandle Open(string name)=>CreateFileW(name,0,Share,IntPtr.Zero,OpenExisting,0,IntPtr.Zero);
    static string? Final(SafeFileHandle handle,uint flags)
    {
        var path=new StringBuilder(32768);
        uint n=GetFinalPathNameByHandleW(handle,path,(uint)path.Capacity,flags);
        return n>0&&n<(uint)path.Capacity?path.ToString():null;
    }
    static byte[]? Query(SafeFileHandle disk,int property)
    {
        byte[] input=new byte[12],output=new byte[4096];BinaryPrimitives.WriteInt32LittleEndian(input,property);
        if(!DeviceIoControl(disk,QueryProperty,input,(uint)input.Length,output,(uint)output.Length,out uint n,IntPtr.Zero)||n<8||n>output.Length)return null;
        return output[..(int)n];
    }
    internal static ModelMedium Classify(byte[]? descriptor,byte[]? penalty)
    {
        int bus=descriptor?.Length>=32?BinaryPrimitives.ReadInt32LittleEndian(descriptor.AsSpan(28)):0;
        // StorageBusTypeNvme=17; virtual, file-backed, spaces and unknown buses are not proof of media.
        if(bus==17)return ModelMedium.Nvme;
        if(bus is 0 or 14 or 15 or 16 or 19)return ModelMedium.Unknown;
        if(penalty==null||penalty.Length<9||BinaryPrimitives.ReadUInt32LittleEndian(penalty.AsSpan(4))<9||penalty[8]>1)return ModelMedium.Unknown;
        return penalty[8]==1?ModelMedium.Rotational:ModelMedium.Ssd;
    }
    internal static ModelMedium Probe(string path)
    {
        if(!OperatingSystem.IsWindows()||!Environment.Is64BitProcess)return ModelMedium.Unknown;
        try{
            using var file=File.OpenHandle(path,FileMode.Open,FileAccess.Read,FileShare.ReadWrite|FileShare.Delete);
            string? final=Final(file,1); // VOLUME_NAME_GUID
            if(final==null||!final.StartsWith(@"\\?\Volume{",StringComparison.OrdinalIgnoreCase)){
                string? dos=Final(file,0);
                return dos?.StartsWith(@"\\?\UNC\",StringComparison.OrdinalIgnoreCase)==true?ModelMedium.Remote:ModelMedium.Unknown;
            }
            int end=final.IndexOf('}');
            if(end<0)return ModelMedium.Unknown;
            using var volume=Open(final[..(end+1)]);
            if(volume.IsInvalid)return ModelMedium.Unknown;
            // DISK_EXTENT is 24 bytes aligned to 8; VOLUME_DISK_EXTENTS header is 8.
            byte[] extents=new byte[8+128*24];
            if(!DeviceIoControl(volume,DiskExtents,null,0,extents,(uint)extents.Length,out uint bytes,IntPtr.Zero)||bytes<32)return ModelMedium.Unknown;
            uint count=BinaryPrimitives.ReadUInt32LittleEndian(extents);
            if(count==0||count>128||bytes<8+count*24)return ModelMedium.Unknown;
            var media=new HashSet<ModelMedium>();
            var seen=new HashSet<uint>();
            for(int i=0;i<count;i++){
                uint disk=BinaryPrimitives.ReadUInt32LittleEndian(extents.AsSpan(8+i*24));
                if(!seen.Add(disk))continue;
                using var physical=Open(@"\\.\PhysicalDrive"+disk);
                if(physical.IsInvalid)return ModelMedium.Unknown;
                media.Add(Classify(Query(physical,0),Query(physical,7)));
            }
            if(media.Contains(ModelMedium.Unknown))return ModelMedium.Unknown;
            return media.Count==1?media.Single():ModelMedium.Mixed;
        }catch(Exception e) when(e is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException or EntryPointNotFoundException){return ModelMedium.Unknown;}
    }
    [StructLayout(LayoutKind.Sequential)]
    struct MemoryStatus
    {
        public uint Length,Load;
        public ulong TotalPhysical,AvailablePhysical,TotalPageFile,AvailablePageFile,TotalVirtual,AvailableVirtual,AvailableExtendedVirtual;
    }
    [DllImport("kernel32.dll",SetLastError=true)]
    [return:MarshalAs(UnmanagedType.Bool)]
    static extern bool GlobalMemoryStatusEx(ref MemoryStatus status);
    internal static long AvailableRam()
    {
        if(!OperatingSystem.IsWindows())return 0;
        var status=new MemoryStatus{Length=(uint)Marshal.SizeOf<MemoryStatus>()};
        return GlobalMemoryStatusEx(ref status)?(long)Math.Min(status.AvailablePhysical,(ulong)long.MaxValue):0;
    }
}
