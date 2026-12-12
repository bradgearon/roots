# Roots Memory Mesh starter

From the repository root in a VS2022 developer PowerShell:

```powershell
cmake -S memory-mesh -B build/memory-mesh -G 'Visual Studio 17 2022' -A x64
cmake --build build/memory-mesh --config Release
ctest --test-dir build/memory-mesh -C Release --output-on-failure
& .\build\memory-mesh\Release\roots-memory-settings.exe
& .\build\memory-mesh\Release\roots-memory-bench.exe
```

The UI saves to %LOCALAPPDATA%\RootsMemoryMesh\settings.ini. The scratch arena test uses the entered directory and cap. The standalone benchmark uses its own default policy and a temporary directory; it does not read UI settings. No driver is installed. See docs/PLAN.md for boundaries and subsequent integration. This is a standalone starter on feature/windows-native-gds; DMA integration is pending. Portable C++ policy test passed on Linux; Windows targets require local compilation and tests.
