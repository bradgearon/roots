"""RQA2 PCM publication to an inherited anonymous Windows mapping.
Published ranges are immutable until the next request; only descriptors use the pipe.
"""
import ctypes
import os
import struct

CAPACITY=32*1920*4

class SharedPCM:
    def __init__(self,handle):
        if os.name!="nt" or not isinstance(handle,int) or handle<=0:
            raise ValueError("expected private inherited Windows mapping")
        from ctypes import wintypes
        api=ctypes.WinDLL("kernel32",use_last_error=True)
        api.MapViewOfFile.argtypes=(wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,ctypes.c_size_t)
        api.MapViewOfFile.restype=ctypes.c_void_p
        api.UnmapViewOfFile.argtypes=(ctypes.c_void_p,)
        api.UnmapViewOfFile.restype=wintypes.BOOL
        api.CloseHandle.argtypes=(wintypes.HANDLE,)
        api.CloseHandle.restype=wintypes.BOOL
        self.api=api;self.view=None;self.used=0
        try:
            os.set_handle_inheritable(handle,False)
            self.view=api.MapViewOfFile(handle,0x0002,0,0,CAPACITY)
            if not self.view: raise ctypes.WinError(ctypes.get_last_error())
        finally:
            api.CloseHandle(handle)
    def begin(self):
        if not self.view: raise RuntimeError("PCM mapping closed")
        self.used=0
    def publish(self,output,data):
        if not self.view or not data or len(data)%4 or self.used+len(data)>CAPACITY:
            raise ValueError("shared PCM extent")
        ctypes.memmove(self.view+self.used,data,len(data))
        self.used+=len(data)
        output.write(b"M"+struct.pack("<I",len(data)//4))
        output.flush()
    def close(self):
        if self.view:
            self.api.UnmapViewOfFile(self.view)
            self.view=None
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
