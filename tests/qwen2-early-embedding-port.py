#!/usr/bin/env python3
"""Add a narrowly scoped Qwen2 prompt-embedding admission experiment to Roots.
Does not port QKV, transformer layers, resident KV, logits or early delivery.
Run against the Roots checkout before the normal patched engine rebuild.
"""
import argparse
from pathlib import Path
import sys

MARKER = 'roots_qwen2_early_prompt_admission_v1'
BLOCK = r'''
# Experimental Qwen2 prompt embedding only. Preserve all existing geometry,
# token-count and graph-input guards. Do not admit Qwen2 to the Mistral3 QKV chain.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_early_prompt_admission_v1' {
    param($s)
    Replace-One $s 'const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3;' @'
const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3 || arch==LLM_ARCH_QWEN2; // roots_qwen2_early_prompt_admission_v1
'@
}
Edit-Source 'src/llama-graph.cpp' 'roots_qwen2_early_prompt_graph_v1' {
    param($s)
    Replace-One $s 'const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3) &&' @'
const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3 || arch==LLM_ARCH_QWEN2) && // roots_qwen2_early_prompt_graph_v1
'@
}
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--apply', action='store_true', help='Actually edit the Roots patch script; default is check only')
    a=p.parse_args()
    path=a.repo/'scripts'/'Apply-LlamaVulkanBar.ps1'
    raw=path.read_bytes(); source=raw.decode('utf-8-sig')
    if MARKER in source:
        print('Qwen2 embedding patch already present:', path); return 0
    anchors=('const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3;', 'const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3) &&')
    for anchor in anchors:
        if source.count(anchor)!=1:
            p.error('expected exactly one verified anchor: '+anchor)
    if not a.apply:
        print('Verified both anchors. Run again with --apply to install experiment.'); return 0
    # Preserve the original bytes, newline convention and any BOM.
    backup=path.with_suffix(path.suffix+'.qwen2-embedding.bak')
    with backup.open('xb') as f: f.write(raw)
    newline=b'\r\n' if b'\r\n' in raw else b'\n'
    appended=BLOCK.replace('\n',newline.decode()).encode('utf-8')
    tmp=path.with_suffix(path.suffix+'.qwen2.tmp')
    with tmp.open('xb') as f: f.write(raw+newline+appended)
    tmp.replace(path)
    print('Updated:', path, '\nBackup:', backup, '\nRebuild the patched llama engine before testing.')
    return 0

if __name__=='__main__':
    raise SystemExit(main())
