# Scheduled Task entry point. Never a child of the GitHub runner.
# Own the entire launcher process tree from before its first instruction.
[CmdletBinding()]
param([switch]$LocalOnly,[switch]$Node)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($LocalOnly -and $Node) { throw 'Cannot combine local-only and node mode.' }
New-Item -ItemType Directory -Force (Join-Path $root 'logs') | Out-Null
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
public static class RootsRunnerOwnedProcess
{
    [StructLayout(LayoutKind.Sequential)] struct BasicLimits {
        public long a,b; public uint flags; public UIntPtr c,d;
        public uint e; public UIntPtr f; public uint g,h;
    }
    [StructLayout(LayoutKind.Sequential)] struct Io {
        public ulong a,b,c,d,e,f;
    }
    [StructLayout(LayoutKind.Sequential)] struct Extended {
        public BasicLimits basic; public Io io; public UIntPtr a,b,c,d;
    }
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)] struct Startup {
        public uint cb; public string reserved,desktop,title;
        public uint x,y,xSize,ySize,xChars,yChars,fill,flags;
        public ushort show,reserved2; public IntPtr reservedPtr,stdin,stdout,stderr;
    }
    [StructLayout(LayoutKind.Sequential)] struct Proc {
        public IntPtr process,thread; public uint pid,tid;
    }
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr CreateJobObject(IntPtr attributes,string name);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetInformationJobObject(IntPtr job,int kind,ref Extended limits,uint size);
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern bool CreateProcess(string application,StringBuilder command,
        IntPtr processAttributes,IntPtr threadAttributes,bool inherit,uint flags,
        IntPtr environment,string directory,ref Startup startup,out Proc process);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool AssignProcessToJobObject(IntPtr job,IntPtr process);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern uint ResumeThread(IntPtr thread);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern uint WaitForSingleObject(IntPtr handle,uint milliseconds);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetExitCodeProcess(IntPtr process,out uint code);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool TerminateProcess(IntPtr process,uint code);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    static Exception Error(string message) {
        return new Win32Exception(Marshal.GetLastWin32Error(),message);
    }
    public static int Run(string root,string shell,bool localOnly,bool node) {
        IntPtr job=CreateJobObject(IntPtr.Zero,null);
        if(job==IntPtr.Zero) throw Error("CreateJobObject");
        Proc p=new Proc();
        bool assigned=false;
        try {
            Extended limits=new Extended(); limits.basic.flags=0x2000;
            if(!SetInformationJobObject(job,9,ref limits,(uint)Marshal.SizeOf(typeof(Extended))))
                throw Error("Set kill-on-close");
            Startup startup=new Startup(); startup.cb=(uint)Marshal.SizeOf(typeof(Startup));
            // No interpolated user command or path is passed to cmd. CWD is separate.
            string command="cmd.exe /d /s /c \"call launch.cmd --prebuilt"+
                (localOnly?" --local-only":"")+(node?" --node":"")+" >> logs\\runner-host.log 2>&1\"";
            if(!CreateProcess(shell,new StringBuilder(command),IntPtr.Zero,IntPtr.Zero,false,
                0x08000004,IntPtr.Zero,root,ref startup,out p))
                throw Error("Create suspended launcher");
            if(!AssignProcessToJobObject(job,p.process)) throw Error("Assign launcher job");
            assigned=true;
            if(ResumeThread(p.thread)==0xffffffff) throw Error("Resume launcher");
            if(WaitForSingleObject(p.process,0xffffffff)!=0) throw Error("Wait for launcher");
            uint code;
            if(!GetExitCodeProcess(p.process,out code)) throw Error("Get launcher exit code");
            return unchecked((int)code);
        } finally {
            // Assignment failures must not leave even a suspended orphan.
            if(p.process!=IntPtr.Zero && !assigned) TerminateProcess(p.process,1);
            CloseHandle(job);
            if(p.thread!=IntPtr.Zero) CloseHandle(p.thread);
            if(p.process!=IntPtr.Zero) CloseHandle(p.process);
        }
    }
}
'@
$log = Join-Path $root 'logs\runner-host.log'
# Keep routine logs local. Rotate only while no launcher is running.
if ((Test-Path $log) -and (Get-Item $log).Length -gt 32MB) {
    Move-Item -LiteralPath $log -Destination "$log.previous" -Force
}
Add-Content -LiteralPath $log -Value ("`n[{0:o}] Roots runner starting" -f [DateTime]::UtcNow)
try {
    $result = [RootsRunnerOwnedProcess]::Run($root,$env:ComSpec,$LocalOnly.IsPresent,$Node.IsPresent)
    Add-Content -LiteralPath $log -Value ("[{0:o}] Launcher exited {1}" -f [DateTime]::UtcNow,$result)
    # A resident host returning normally is also unexpected; scheduler retries.
    if ($result -eq 0) { exit 1 }
    exit $result
} catch {
    Add-Content -LiteralPath $log -Value ("[{0:o}] Supervisor failed: {1}" -f [DateTime]::UtcNow,$_.Exception.Message)
    exit 1
}
