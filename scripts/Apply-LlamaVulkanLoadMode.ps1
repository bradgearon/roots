param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
$head=git -C $source rev-parse HEAD
if($LASTEXITCODE -ne 0 -or $head -ne '8642541b255bfb5dc39cd351a178be09013a55d6'){throw 'Vulkan NVMe load mode requires pinned b11960.'}
$utf8=[Text.UTF8Encoding]::new($false)
function Replace-One([string]$s,[string]$a,[string]$b){
    $s=$s.Replace([string][char]13,'');$a=$a.Replace([string][char]13,'');$b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Vulkan NVMe load-mode anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        $out=& $edit $s
        if(!$out.Contains($marker)){throw "Missing Vulkan NVMe load-mode marker: $relative"}
        [IO.File]::WriteAllText($path,$out,$utf8)
    }
}

# Append an enum value without renumbering existing modes or changing the
# model-parameter layout. Other builds use ordinary mapped loading.
Edit-Source 'include/llama.h' 'LLAMA_LOAD_MODE_VULKAN_NVME' {
    param($s)
    Replace-One $s '        LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available' @'
        LLAMA_LOAD_MODE_DIRECT_IO  =  4, // use direct I/O if available
        LLAMA_LOAD_MODE_VULKAN_NVME = 5, // experimental mapped Vulkan NVMe weights, mmap fallback
'@
}
Edit-Source 'src/llama.cpp' 'case LLAMA_LOAD_MODE_VULKAN_NVME:' {
    param($s)
    $s=Replace-One $s @'
        case LLAMA_LOAD_MODE_DIRECT_IO:
            return "dio";
'@ @'
        case LLAMA_LOAD_MODE_DIRECT_IO:
            return "dio";
        case LLAMA_LOAD_MODE_VULKAN_NVME:
            return "vulkan-nvme";
'@
    Replace-One $s '    if (std::strcmp(str, "dio")        == 0) { return LLAMA_LOAD_MODE_DIRECT_IO;  }' @'
    if (std::strcmp(str, "dio")        == 0) { return LLAMA_LOAD_MODE_DIRECT_IO;  }
    if (std::strcmp(str, "vulkan-nvme") == 0) { return LLAMA_LOAD_MODE_VULKAN_NVME; }
'@
}
Edit-Source 'src/llama-model-loader.cpp' 'load_mode == LLAMA_LOAD_MODE_VULKAN_NVME' {
    param($s)
    Replace-One $s '|| load_mode == LLAMA_LOAD_MODE_AUTO;' '|| load_mode == LLAMA_LOAD_MODE_AUTO || load_mode == LLAMA_LOAD_MODE_VULKAN_NVME;'
}
# Select the policy before metadata caching or allocation starts.
# Never mutate process-wide environment flags during a model load.
Edit-Source 'src/llama.cpp' 'wds_vulkan_load_scope storage_mode(params.load_mode);' {
    param($s)
    Replace-One $s @'
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_metadata_scope wds_init_scope;
        wds_vulkan_trace("metadata constructor begin");
#endif
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_vulkan_load_scope storage_mode(params.load_mode);
        wds_metadata_scope wds_init_scope;
        wds_vulkan_trace("metadata constructor begin");
#else
        if (params.load_mode == LLAMA_LOAD_MODE_VULKAN_NVME && !params.no_alloc) {
            LLAMA_LOG_WARN("%s: Vulkan NVMe loader not built; using mmap fallback\n", __func__);
        }
#endif
'@
}
Edit-Source 'src/llama-model.cpp' 'wds_vulkan_bar_enabled() && !ml.no_alloc ? wds_vulkan_pool_session()' {
    param($s)
    Replace-One $s '    pimpl->wds_pool_session_id = wds_vulkan_pool_session();' '    pimpl->wds_pool_session_id = wds_vulkan_bar_enabled() && !ml.no_alloc ? wds_vulkan_pool_session() : 0;'
}
Edit-Source 'common/arg.cpp' 'vulkan-nvme-load-mode-v1' {
    param($s)
    if($s.Contains('wds-vulkan-load-mode-v1')){
        Replace-One $s 'wds-vulkan-load-mode-v1' 'vulkan-nvme-load-mode-v1'
        return
    }
    $s=Replace-One $s '        "- dio: use DirectIO if available\n"' @'
        "- dio: use DirectIO if available\n"
        "- vulkan-nvme: experimental mapped Vulkan NVMe weights (Windows x64 Vulkan; mmap fallback)\n"
#ifdef WDS_ROOTS_VULKAN_BAR_CAPABILITY
        "vulkan-nvme-load-mode-v1: native per-model Vulkan NVMe loading\n"
#endif
'@
    Replace-One $s '            else if (value == "dio")        { params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;  }' @'
            else if (value == "dio")        { params.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;  }
            else if (value == "vulkan-nvme") { params.load_mode = LLAMA_LOAD_MODE_VULKAN_NVME; }
'@
}
Edit-Source 'tools/llama-bench/llama-bench.cpp' 'mode = LLAMA_LOAD_MODE_VULKAN_NVME;' {
    param($s)
    $s=Replace-One $s '<auto|none|mmap|mlock|mmap+mlock|dio>' '<auto|none|mmap|mlock|mmap+mlock|dio|vulkan-nvme>'
    Replace-One $s @'
                    } else if (m == "dio") {
                        mode = LLAMA_LOAD_MODE_DIRECT_IO;
'@ @'
                    } else if (m == "dio") {
                        mode = LLAMA_LOAD_MODE_DIRECT_IO;
                    } else if (m == "vulkan-nvme") {
                        mode = LLAMA_LOAD_MODE_VULKAN_NVME;
'@
}
Edit-Source 'tests/test-arg-parser.cpp' 'llama_load_mode_from_str("vulkan-nvme")' {
    param($s)
    $s=Replace-One $s @'
    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);
'@ @'
    argv = {"binary_name", "-lm", "dio"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    argv = {"binary_name", "--load-mode", "vulkan-nvme"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_VULKAN_NVME);
    assert(llama_load_mode_from_str("vulkan-nvme") == LLAMA_LOAD_MODE_VULKAN_NVME);
    assert(std::string(llama_load_mode_name(LLAMA_LOAD_MODE_VULKAN_NVME)) == "vulkan-nvme");
    argv = {"binary_name", "--load-mode", "mmap"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_MMAP);
'@
    Replace-One $s @'
    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);
'@ @'
    setenv("LLAMA_ARG_LOAD_MODE", "dio", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_DIRECT_IO);

    setenv("LLAMA_ARG_LOAD_MODE", "vulkan-nvme", true);
    argv = {"binary_name"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.load_mode == LLAMA_LOAD_MODE_VULKAN_NVME);
'@
}
Write-Host 'Applied native --load-mode vulkan-nvme API, CLI, benchmark and parser tests.'
