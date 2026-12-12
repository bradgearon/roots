param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
$head=git -C $source rev-parse HEAD
if($LASTEXITCODE -ne 0 -or $head -ne '8642541b255bfb5dc39cd351a178be09013a55d6'){throw 'NVMe options require pinned b11960.'}
$utf8=[Text.UTF8Encoding]::new($false)
function Replace-One([string]$s,[string]$a,[string]$b){
    $s=$s.Replace([string][char]13,'');$a=$a.Replace([string][char]13,'');$b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "NVMe options anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        $out=& $edit $s
        if(!$out.Contains($marker)){throw "Missing NVMe options marker: $relative"}
        [IO.File]::WriteAllText($path,$out,$utf8)
    }
}
# A separate options struct/API avoids changing llama_model_params layout.
Edit-Source 'include/llama.h' 'struct llama_nvme_load_params {' {
    param($s)
    $s=Replace-One $s '    LLAMA_API enum llama_load_mode llama_load_mode_from_str(const char * str);' @'
    LLAMA_API enum llama_load_mode llama_load_mode_from_str(const char * str);

    // Zero selects the native/legacy default for numeric fields; verify=-1
    // keeps the default diagnostic policy (normally off), 0=off, 1=on.
    struct llama_nvme_load_params {
        int32_t chunk_kib;
        int32_t queue_depth;
        int32_t inflight_mib;
        int32_t verify;
    };
    LLAMA_API bool llama_nvme_load_params_valid(struct llama_nvme_load_params options);
'@
    Replace-One $s @'
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);
'@ @'
    LLAMA_API struct llama_model * llama_model_load_from_file(
                             const char * path_model,
              struct llama_model_params   params);

    // Per-call NVMe options; other modes keep their ordinary loader.
    LLAMA_API struct llama_model * llama_model_load_from_file_with_nvme(
                             const char * path_model,
              struct llama_model_params   params,
          struct llama_nvme_load_params   options);
'@
}
Edit-Source 'src/llama.cpp' 'llama_model_load_from_file_with_nvme(' {
    param($s)
    Replace-One $s 'struct llama_model * llama_model_load_from_splits(' @'
bool llama_nvme_load_params_valid(struct llama_nvme_load_params o) {
    if ((o.chunk_kib != 0 && (o.chunk_kib < 4 || o.chunk_kib > 65536)) ||
        o.queue_depth < 0 || o.queue_depth > 32 ||
        (o.inflight_mib != 0 && (o.inflight_mib < 64 || o.inflight_mib > 256)) ||
        o.verify < -1 || o.verify > 1) return false;
    return !o.chunk_kib || !o.queue_depth || !o.inflight_mib ||
        int64_t(o.chunk_kib)*o.queue_depth <= int64_t(o.inflight_mib)*1024;
}

struct llama_model * llama_model_load_from_file_with_nvme(
        const char * path_model, struct llama_model_params params,
        struct llama_nvme_load_params options) {
    if (!llama_nvme_load_params_valid(options)) {
        LLAMA_LOG_ERROR("%s: invalid NVMe chunk size, queue depth, in-flight budget or verify option\n", __func__);
        return nullptr;
    }
#ifdef WDS_LLAMA_VULKAN_BAR
    // Lifetime covers the complete synchronous call, including errors.
    vulkan_nvme_options_scope scope(options);
#endif
    return llama_model_load_from_file(path_model,params);
}

struct llama_model * llama_model_load_from_splits(
'@
}
Edit-Source 'common/common.h' 'llama_nvme_load_params nvme' {
    param($s)
    Replace-One $s '    enum llama_load_mode  load_mode  = LLAMA_LOAD_MODE_AUTO; // how to load the model' @'
    enum llama_load_mode  load_mode  = LLAMA_LOAD_MODE_AUTO; // how to load the model
    llama_nvme_load_params nvme = {0,0,0,-1};
'@
}
Edit-Source 'common/common.cpp' 'llama_model_load_from_file_with_nvme(params.model.path.c_str()' {
    param($s)
    Replace-One $s '    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);' '    llama_model * model = llama_model_load_from_file_with_nvme(params.model.path.c_str(), mparams, params.nvme);'
}
Edit-Source 'common/arg.cpp' 'vulkan-nvme-options-v1' {
    param($s)
    $s=Replace-One $s '    ).set_env("LLAMA_ARG_LOAD_MODE"));' @'
    ).set_env("LLAMA_ARG_LOAD_MODE"));
    add_opt(common_arg(
        {"--nvme-chunk-kib"}, "N",
        "vulkan-nvme-options-v1: NVMe request size in KiB (4..65536; native default 16384)",
        [](common_params & params, int value) {
            if (value < 4 || value > 65536) throw std::invalid_argument("NVMe chunk must be 4..65536 KiB");
            params.nvme.chunk_kib = value;
        }
    ).set_env("LLAMA_ARG_NVME_CHUNK_KIB"));
    add_opt(common_arg(
        {"--nvme-queue-depth"}, "N",
        "NVMe outstanding request count (1..32; native default derived from budget/chunk, normally 16)",
        [](common_params & params, int value) {
            if (value < 1 || value > 32) throw std::invalid_argument("NVMe queue depth must be 1..32");
            params.nvme.queue_depth = value;
        }
    ).set_env("LLAMA_ARG_NVME_QUEUE_DEPTH"));
    add_opt(common_arg(
        {"--nvme-inflight-mib"}, "N",
        "NVMe in-flight byte budget in MiB (64..256; native default 256)",
        [](common_params & params, int value) {
            if (value < 64 || value > 256) throw std::invalid_argument("NVMe budget must be 64..256 MiB");
            params.nvme.inflight_mib = value;
        }
    ).set_env("LLAMA_ARG_NVME_INFLIGHT_MIB"));
    add_opt(common_arg(
        {"--nvme-verify"}, "0|1",
        "NVMe diagnostic GPU byte readback (default off; 0=off, 1=on)",
        [](common_params & params, int value) {
            if (value < 0 || value > 1) throw std::invalid_argument("NVMe verify must be 0 or 1");
            params.nvme.verify = value;
        }
    ).set_env("LLAMA_ARG_NVME_VERIFY"));
'@
    Replace-One $s '        if (ctx_arg.params.usage) {' @'
        if (!llama_nvme_load_params_valid(ctx_arg.params.nvme)) {
            throw std::invalid_argument("NVMe request configuration exceeds the in-flight budget or is invalid");
        }
        if (ctx_arg.params.usage) {
'@
}
Edit-Source 'tools/llama-bench/llama-bench.cpp' 'llama_model_load_from_file_with_nvme(inst.model.c_str()' {
    param($s)
    $s=Replace-One $s '    output_formats                   output_format_stderr;' @'
    output_formats                   output_format_stderr;
    llama_nvme_load_params            nvme = {0,0,0,-1};
'@
    $s=Replace-One $s '    printf("  -lzm, --lazy-mode <on|auto|off>                   (default: %s)\n", join(transform_to_str(cmd_params_defaults.lazy_mode, lazy_mode_str), ",").c_str());' @'
    printf("  --nvme-chunk-kib <4..65536>                       (native default: 16384)\n");
    printf("  --nvme-queue-depth <1..32>                        (native default: derived, normally 16)\n");
    printf("  --nvme-inflight-mib <64..256>                     (native default: 256)\n");
    printf("  --nvme-verify <0|1>                              (default: 0)\n");
    printf("  -lzm, --lazy-mode <on|auto|off>                   (default: %s)\n", join(transform_to_str(cmd_params_defaults.lazy_mode, lazy_mode_str), ",").c_str());
'@
    $s=Replace-One $s '            } else if (arg == "-lzm" || arg == "--lazy-mode") {' @'
            } else if (arg == "--nvme-chunk-kib" || arg == "--nvme-queue-depth" ||
                       arg == "--nvme-inflight-mib" || arg == "--nvme-verify") {
                if (++i >= argc) {
                    invalid_param = true;
                    break;
                }
                size_t end=0;
                const std::string value=argv[i];
                const int n=std::stoi(value,&end);
                if (end!=value.size()) { invalid_param=true; break; }
                if (arg=="--nvme-chunk-kib" && n>=4 && n<=65536) params.nvme.chunk_kib=n;
                else if (arg=="--nvme-queue-depth" && n>=1 && n<=32) params.nvme.queue_depth=n;
                else if (arg=="--nvme-inflight-mib" && n>=64 && n<=256) params.nvme.inflight_mib=n;
                else if (arg=="--nvme-verify" && n>=0 && n<=1) params.nvme.verify=n;
                else { invalid_param=true; break; }
            } else if (arg == "-lzm" || arg == "--lazy-mode") {
'@
    $s=Replace-One $s @'
    if (invalid_param) {
        fprintf(stderr, "error: invalid parameter for argument: %s\n", arg.c_str());
'@ @'
    if (!llama_nvme_load_params_valid(params.nvme)) {
        fprintf(stderr, "error: NVMe request configuration exceeds the in-flight budget or is invalid\n");
        exit(1);
    }
    if (invalid_param) {
        fprintf(stderr, "error: invalid parameter for argument: %s\n", arg.c_str());
'@
    Replace-One $s '            lmodel = llama_model_load_from_file(inst.model.c_str(), mparams);' '            lmodel = llama_model_load_from_file_with_nvme(inst.model.c_str(), mparams, params.nvme);'
}
Edit-Source 'tests/test-arg-parser.cpp' 'params.nvme.chunk_kib == 16384' {
    param($s)
    Replace-One $s '    // multi-value args (CSV)' @'
    argv = {"binary_name", "--load-mode", "vulkan-nvme", "--nvme-chunk-kib", "16384",
            "--nvme-queue-depth", "16", "--nvme-inflight-mib", "256", "--nvme-verify", "1"};
    assert(true == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));
    assert(params.nvme.chunk_kib == 16384 && params.nvme.queue_depth == 16 &&
           params.nvme.inflight_mib == 256 && params.nvme.verify == 1);
    assert(llama_nvme_load_params_valid({32768,8,256,0}));
    assert(llama_nvme_load_params_valid({65536,4,256,0}));
    assert(!llama_nvme_load_params_valid({65536,8,256,0}));
    assert(!llama_nvme_load_params_valid({65537,1,256,0}));
    argv = {"binary_name", "--nvme-chunk-kib", "65536", "--nvme-queue-depth", "8", "--nvme-inflight-mib", "256"};
    assert(false == common_params_parse(argv.size(), list_str_to_char(argv).data(), params, LLAMA_EXAMPLE_COMMON));

    // multi-value args (CSV)
'@
}
Write-Host 'Applied native NVMe transfer options for the CLI, benchmark and C API.'
