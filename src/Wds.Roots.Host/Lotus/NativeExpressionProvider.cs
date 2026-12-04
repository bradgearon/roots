// Copyright (c) 2026 We Develop Software LLC. All rights reserved.
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json.Nodes;
using Wds.Roots.Api.Lotus;

namespace Wds.Roots.Host;

internal static class NativeExpressionProvider
{
    const string Library="roots_expression_runtime";
    static readonly SemaphoreSlim Admission=new(2,2);
    static readonly UTF8Encoding Utf8=new(false,true);

    [DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory|DllImportSearchPath.SafeDirectories)]
    [DllImport(Library,EntryPoint="rx_run_v1",CallingConvention=CallingConvention.Cdecl,ExactSpelling=true)]
    static extern int Execute(byte[] recipe,nuint recipeSize,byte[] frame,nuint frameSize,
        byte[] version,nuint versionSize,out IntPtr output,out nuint outputSize);
    [DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory|DllImportSearchPath.SafeDirectories)]
    [DllImport(Library,EntryPoint="rx_free_v1",CallingConvention=CallingConvention.Cdecl,ExactSpelling=true)]
    static extern void Free(IntPtr output);

    internal static JsonObject Compose(ExpressionCompose request,CancellationToken ct)
    {
        request.Validate();ct.ThrowIfCancellationRequested();
        if(!Admission.Wait(0))throw new InvalidOperationException("expression_busy");
        IntPtr output=IntPtr.Zero;
        try{
            byte[] recipe=Utf8.GetBytes(request.Recipe),frame=Utf8.GetBytes(request.Frame),version=Utf8.GetBytes(request.ResourceVersion);
            int status=Execute(recipe,(nuint)recipe.Length,frame,(nuint)frame.Length,version,(nuint)version.Length,out output,out nuint count);
            if(status==1)throw new ArgumentException("expression_invalid_recipe_frame_or_resource_version");
            if(status==2)throw new InvalidOperationException("expression_execution_budget_or_failure");
            if(status!=0||output==IntPtr.Zero||count==0||count>65538)
                throw new InvalidOperationException("expression_provider_failure");
            var bytes=new byte[(int)count];Marshal.Copy(output,bytes,0,bytes.Length);
            ct.ThrowIfCancellationRequested();
            var result=JsonNode.Parse(Utf8.GetString(bytes)) as JsonObject??throw new InvalidOperationException("expression_invalid_response");
            if(result["version"]?.GetValue<int>()!=1||result["resourceVersion"]?.GetValue<string>()!=request.ResourceVersion)
                throw new InvalidOperationException("expression_invalid_response");
            return result;
        }catch(Exception e) when(e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException){
            throw new InvalidOperationException("expression_native_provider_missing",e);
        }finally{
            try{if(output!=IntPtr.Zero)Free(output);}
            finally{Admission.Release();}
        }
    }
}
