#!/usr/bin/env python3
"""RMT1 expert access replay. Immutable packed regions; no device allocation or IO benchmark."""
import argparse
import collections
import json
import math
import pathlib
import re
import runpy
import tempfile

SUFFIXES = ('.ffn_gate_exps.weight', '.ffn_up_exps.weight',
            '.ffn_gate_up_exps.weight', '.ffn_down_exps.weight')
GIB = 1 << 30


def require(condition, message):
    if not condition:
        raise ValueError(message)


def model_catalog(path):
    here = pathlib.Path(__file__).resolve().parent
    api = runpy.run_path(str(here / 'analytic-plan.py'))
    cat = runpy.run_path(str(here.parent / 'computational-tensor' / 'spark-fixture.py'))['catalog']
    size, base, entries, meta = cat(path)
    require(meta.get('split.count', 1) == 1, 'split GGUF not supported')
    tensors = {}
    for name, (dims, typ, offset) in entries.items():
        if not name.endswith(SUFFIXES):
            continue
        require(typ in api['FORMATS'], 'unknown expert format: ' + name)
        e = api['expert_accounting'](typ, dims, name, meta)
        require(e is not None, 'unsupported expert metadata/shape: ' + name)
        start = base + offset
        end = start + e['all_expert_bytes']
        require(offset >= 0 and base <= start < end <= size, 'expert extent: ' + name)
        tensors[name] = dict(type=typ, cols=dims[0], rows=dims[1], experts=dims[2],
                             slots=e['selected_experts'], expert_bytes=e['one_expert_bytes'],
                             file_offset=start, stored_bytes=e['all_expert_bytes'])
    require(tensors, 'no recognized expert tensors')
    spans = sorted((x['file_offset'], x['file_offset'] + x['stored_bytes']) for x in tensors.values())
    require(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), 'overlapping expert extents')
    return size, tensors


def canonical_tensor_name(name, tensors):
    # Exact catalog name wins. Known scheduler copy names can be nested
    # when a tensor crosses CPU/CUDA. Geometry is checked after resolution.
    for _ in range(8):
        if name in tensors:
            return name
        m = re.fullmatch(r'(?:CPU|CUDA0)#(.+)#\d+', name)
        if not m:
            break
        name = m[1]
    require(name in tensors, 'unmapped tensor: ' + name)
    return name


def read_trace(path, file_bytes, tensors):
    require(path.is_file(), f'routing trace not found: {path}; run rax-live-probe with --moe-trace first and check rax_moe_access_result=validated')
    require(path.stat().st_size <= 64 * 1024 * 1024, 'trace exceeds diagnostic limit')
    with path.open(encoding='utf-8') as f:
        h = f.readline().rstrip('\r\n').split('\t')
        require(len(h) == 4 and h[0] == 'RMT1', 'invalid RMT1 header')
        size, steps, prompts = map(int, h[1:])
        require(size == file_bytes and 2 <= steps <= 32 and prompts == 2, 'trace/model extent or token bounds')
        expected = [(p, s) for p in range(prompts) for s in range(steps)]
        groups = collections.defaultdict(set)
        batches = []
        last = (-1, -1)
        footer = False
        for line in f:
            a = line.rstrip('\r\n').split('\t')
            require(not footer, 'data after trace footer')
            if a[0] == 'END':
                require(len(a) == 3 and int(a[1]) == len(batches) and a[2] == 'stock_exact', 'invalid trace footer')
                footer = True
                continue
            require(a[0] == 'A' and len(a) >= 11 and len(batches) < 131072, 'invalid access record')
            p, step = map(int, a[1:3]); token = (p, step)
            require(0 <= p < prompts and 0 <= step < steps and token >= last, 'trace order')
            last = token
            name = canonical_tensor_name(a[3], tensors)
            t = tensors[name]
            typ, cols, rows, experts, vectors, one = map(int, a[4:10])
            require((typ, cols, rows, experts, one) == tuple(t[k] for k in ('type','cols','rows','experts','expert_bytes')), 'tensor geometry mismatch: ' + name)
            ids = list(map(int, a[10:]))
            require(len(ids) == t['slots'] and vectors > 0 and len(ids) % vectors == 0 and all(0 <= i < experts for i in ids), 'routing IDs/shape')
            require(name not in groups[token], 'duplicate projection in token: ' + name)
            groups[token].add(name)
            batches.append((token, tuple((name, i) for i in dict.fromkeys(ids))))
        require(footer and list(groups) == expected, 'truncated/incomplete token trace')
        require(all(v == tensors.keys() for v in groups.values()), 'trace does not cover every cataloged expert projection per token')
    return batches


def select_pins(training, sizes, budget):
    # Density = avoided future bytes / resident bytes = hit frequency.
    # Greedy integral admission, not a globally optimal knapsack solver.
    counts = collections.Counter(k for _, keys in training for k in keys)
    pins = set()
    for k, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if n > 1 and sizes[k] <= budget:
            pins.add(k); budget -= sizes[k]
    return pins


def replay(batches, sizes, gpu_budget, ram_budget, pins=frozenset(), warm_ram=False):
    require(batches and gpu_budget > 0 and ram_budget >= 0, 'invalid replay budget or empty trace')
    require(all(sizes[k] > 0 for _, keys in batches for k in keys), 'empty region')
    peak_batch = max(sum(sizes[k] for k in keys) for _, keys in batches)
    require(peak_batch <= gpu_budget, 'GPU budget cannot admit one full routed group')
    require(sum(sizes[k] for k in pins) + peak_batch <= gpu_budget, 'pins leave insufficient batch headroom')
    gpu, ram = collections.OrderedDict(), collections.OrderedDict()
    gbytes = rbytes = 0
    if warm_ram:
        require(sum(sizes.values()) <= ram_budget, 'complete immutable RAM backing exceeds budget')
        ram.update((k, None) for k in sorted(sizes))
        rbytes = sum(sizes.values())
    initial_ram_bytes = rbytes
    m = collections.Counter()
    m['peak_ram_bytes'] = rbytes
    tokens = collections.defaultdict(collections.Counter)
    seen = set()
    for token, keys in batches:
        need = set(keys)
        require(len(need) == len(keys), 'replay expects unique regions per batch')
        q = tokens[token]
        for k in keys:
            n = sizes[k]; seen.add(k)
            m['requests'] += 1; m['selected_bytes'] += n; q['selected_bytes'] += n
            if k in gpu:
                gpu.move_to_end(k); m['gpu_hits'] += 1; m['gpu_hit_bytes'] += n
                continue
            while gbytes + n > gpu_budget:
                ev = next((v for v in gpu if v not in need and v not in pins), None)
                require(ev is not None, 'atomic admission invariant')
                gbytes -= sizes[ev]; del gpu[ev]; m['gpu_evictions'] += 1
            if k in ram:
                ram.move_to_end(k); m['ram_hit_bytes'] += n
            else:
                m['source_read_bytes'] += n; q['source_read_bytes'] += n
                # RAM copies independent from GPU copies. An item larger
                # than RAM cache uses separate transient staging, not cache.
                if n <= ram_budget:
                    while rbytes + n > ram_budget:
                        ev, _ = ram.popitem(last=False); rbytes -= sizes[ev]; m['ram_evictions'] += 1
                    ram[k] = None; rbytes += n
            m['upload_bytes'] += n; q['upload_bytes'] += n
            gpu[k] = None; gbytes += n
            m['peak_gpu_bytes'] = max(m['peak_gpu_bytes'], gbytes)
            m['peak_ram_bytes'] = max(m['peak_ram_bytes'], rbytes)
        require(need <= gpu.keys() and gbytes <= gpu_budget and rbytes <= ram_budget, 'batch residency invariant')
    require(m['selected_bytes'] == m['gpu_hit_bytes'] + m['upload_bytes'], 'GPU byte conservation')
    require(m['upload_bytes'] == m['ram_hit_bytes'] + m['source_read_bytes'], 'RAM byte conservation')
    unique = sum(sizes[k] for k in seen)
    require(m['upload_bytes'] >= unique, 'cold compulsory upload lower bound')
    return dict(m, tokens=len(tokens), batches=len(batches), max_group_bytes=peak_batch,
                unique_cold_bytes=unique, startup_ram_preload_bytes=initial_ram_bytes, warm_ram=warm_ram, pinned_budget_bytes=sum(sizes[k] for k in pins),
                gpu_resident_bytes=gbytes, ram_resident_bytes=rbytes, gpu_download_bytes=0,
                worst_token_upload_bytes=max(t['upload_bytes'] for t in tokens.values()),
                worst_token_source_read_bytes=max(t['source_read_bytes'] for t in tokens.values())) | {
                    k: m[k] for k in ('gpu_hits','gpu_hit_bytes','upload_bytes','ram_hit_bytes','source_read_bytes','peak_gpu_bytes','peak_ram_bytes')}


def scenario(m, link, storage, target):
    n = m['tokens']; selected = m['selected_bytes'] / n
    upload = m['upload_bytes'] / n; source = m['source_read_bytes'] / n
    transfer_s = max(upload / link, source / storage)
    return dict(m, mean_selected_bytes_per_token=selected, mean_upload_bytes_per_token=upload,
                mean_source_bytes_per_token=source, gpu_byte_hit_rate=1 - upload / selected,
                required_gpu_byte_hit_rate=max(0., 1 - link / (target * selected)),
                optimistic_transfer_only_tps=1 / transfer_s if transfer_s else None,
                mean_transfer_budget_pass=upload <= link / target and source <= storage / target,
                worst_token_transfer_budget_pass=m['worst_token_upload_bytes'] <= link / target and m['worst_token_source_read_bytes'] <= storage / target)


def selftest():
    sizes = {k: n for k, n in zip('ABC', (4, 3, 5))}
    batches = [((0, i), k) for i, k in enumerate(('AB', 'AC', 'B', 'AB'))]
    r = replay(batches, sizes, 9, 12)
    require((r['selected_bytes'], r['upload_bytes'], r['source_read_bytes'], r['gpu_hit_bytes'], r['gpu_download_bytes']) == (26, 19, 12, 7, 0), 'known LRU counts')
    r = replay(batches, sizes, 12, 0)
    require(r['upload_bytes'] == r['source_read_bytes'] == 12, 'fully resident cold bound')
    r = replay(batches, sizes, 9, 12, warm_ram=True)
    require(r['source_read_bytes'] == 0 and r['upload_bytes'] == r['ram_hit_bytes'] == 19 and r['startup_ram_preload_bytes'] == 12, 'warm immutable backing')
    try:
        replay(batches, sizes, 9, 11, warm_ram=True)
    except ValueError:
        pass
    else:
        raise ValueError('overbudget warm preload accepted')
    require(select_pins(batches, sizes, 4) == {'A'}, 'deterministic pins')
    for cap in (0, 8):
        try:
            replay(batches, sizes, cap, 12)
        except ValueError:
            pass
        else:
            raise ValueError('oversize group admitted')
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / 'a.rmt'
        tensors = {'blk.0.ffn_gate_up_exps.weight': dict(type=12, cols=256, rows=1, experts=4, slots=2, expert_bytes=144)}
        name = next(iter(tensors))
        lines = ['RMT1\t1000\t2\t2']
        for j in range(2):
            for i in range(2):
                alias = (name, f'CUDA0#{name}#0', f'CPU#{name}#1', f'CPU#CUDA0#{name}#0#1')[j*2+i]
                lines.append(f'A\t{j}\t{i}\t{alias}\t12\t256\t1\t4\t1\t144\t2\t2')
        lines.append('END\t4\tstock_exact')
        p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        b = read_trace(p, 1000, tensors)
        require(len(b) == 4 and b[0][1] == ((name, 2),), 'trace duplicates and names')
        for bad in ('CPU#missing.weight#0', f'OTHER#{name}#0'):
            try:
                canonical_tensor_name(bad, tensors)
            except ValueError:
                pass
            else:
                raise ValueError('unknown scheduler name accepted')
        try:
            read_trace(p.with_name('missing.rmt'), 1000, tensors)
        except ValueError as exc:
            require('routing trace not found' in str(exc), 'missing trace diagnostic')
        else:
            raise ValueError('missing trace accepted')
        p.write_text('\n'.join(lines[:-1]), encoding='utf-8')
        try:
            read_trace(p, 1000, tensors)
        except ValueError:
            pass
        else:
            raise ValueError('truncated trace accepted')
    names = [f'blk.{i}.ffn_gate_up_exps.weight' for i in (26,27)]
    one = 2816//256*1408*144
    ts = {n:dict(type=12,cols=2816,rows=1408,experts=128,slots=8,expert_bytes=one,stored_bytes=128*one) for n in names}
    seq = [((0,0),tuple((n,i) for i in range(8))) for n in names]
    sub, scoped, plan = page_scope(ts,seq,'26-27')
    require(len(sub)==2 and len(scoped)==2 and plan['observed_unique_experts']==16 and
            plan['observed_no_eviction_bytes']==16*one and plan['max_group_bytes']==8*one,
            'multi-layer page scope identity')
    print('rax_expert_cache_selftest=yes byte_conservation=yes atomic_batches=yes synthetic_trace=yes physical_traffic_measured=no')


def write_fabric_fixture(path, file_bytes, tensors, batches, tensor=None, count=8):
    """Bounded real-weight fixture: use observed IDs, synthetic activations.
    No weight reads or payload duplication. The runtime will use real ranges.
    """
    candidates = sorted(n for n,t in tensors.items() if t['type'] in (12,13))
    require(candidates, 'no shared-route expert tensor')
    name = tensor or candidates[0]
    require(name in candidates, 'fixture requires Q4_K/Q5_K expert tensor')
    t = tensors[name]
    selected = [keys for _,keys in batches if keys and keys[0][0] == name][:count]
    require(selected and all(all(k[0] == name for k in keys) for keys in selected), 'fixture observations missing')
    # Replay keys are unique; fixture qualifies region addressing and
    # broadcast preparation, not duplicate routing semantics.
    with path.open('x', encoding='utf-8') as f:
        f.write('RFX1 ' + ' '.join(str(x) for x in (file_bytes,t['file_offset'],t['type'],t['rows'],t['cols'],t['experts'],t['expert_bytes'],len(selected))) + '\n')
        for keys in selected:
            f.write('B ' + str(len(keys)) + ' ' + ' '.join(str(k[1]) for k in keys) + '\n')
        f.write('END\n')
    print('rax_fabric_fixture=yes tensor=' + name, 'groups=' + str(len(selected)),
          'weights=original_gguf activations=synthetic')


def page_scope(tensors, batches, selector):
    m = re.fullmatch(r'([0-9]{1,3})-([0-9]{1,3})', selector)
    require(m is not None, 'page range must be FIRST-LAST (zero-based inclusive)')
    first, last = map(int, m.groups())
    require(0 <= first <= last <= 255 and last-first < 32, 'page range bounds')
    selected = {}
    for layer in range(first,last+1):
        name = f'blk.{layer}.ffn_gate_up_exps.weight'
        require(name in tensors, 'missing selected tensor: ' + name)
        t = tensors[name]
        require((t['type'],t['cols'],t['rows'],t['experts'],t['slots']) == (12,2816,1408,128,8),
                'unqualified page shape: ' + name)
        selected[name] = t
    scoped = [(token,keys) for token,keys in batches if keys and keys[0][0] in selected]
    require(scoped and all(all(k[0] in selected for k in keys) for _,keys in scoped), 'empty/mixed page scope')
    sizes = {(name,e):t['expert_bytes'] for name,t in selected.items() for e in range(t['experts'])}
    seen = {k for _,keys in scoped for k in keys}
    observed = sum(sizes[k] for k in seen)
    total = sum(sizes.values())
    peak = max(sum(sizes[k] for k in keys) for _,keys in scoped)
    mib = 1 << 20
    rounded = (observed+mib-1)//mib
    report = dict(first_layer=first,last_layer=last,tensors=len(selected),records=len(scoped),
                  original_bytes=total,observed_unique_experts=len(seen),
                  observed_no_eviction_bytes=observed,observed_no_eviction_mib=rounded,
                  max_group_bytes=peak,rounded_budget_saving_bytes=total-rounded*mib,
                  live_budget_saves_payload=rounded*mib < total,
                  trace_only=True,stock_gpu_placement_verified=False)
    return selected, scoped, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=pathlib.Path, nargs='?')
    p.add_argument('trace', type=pathlib.Path, nargs='?')
    p.add_argument('--gpu-gib', type=float, help='expert GPU payload GiB (default 10, or observed footprint for --page-range)')
    p.add_argument('--ram-gib', type=float, default=16.)
    p.add_argument('--link-gb-s', type=float, default=32.)
    p.add_argument('--storage-gb-s', type=float, default=12.)
    p.add_argument('--target-tps', type=float, default=160.)
    p.add_argument('--json', type=pathlib.Path)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--fabric-fixture', type=pathlib.Path, help='write bounded real-weight execution fixture')
    p.add_argument('--fixture-tensor', help='exact catalog name (default first Q4_K/Q5_K expert tensor)')
    p.add_argument('--fixture-groups', type=int, default=8)
    p.add_argument('--page-range', help='restrict replay to exact Q4_K gate/up layer range FIRST-LAST')
    a = p.parse_args()
    if a.self_test:
        selftest(); return
    require(a.model and a.trace, 'model and RMT1 trace required')
    auto_gpu = a.gpu_gib is None
    if auto_gpu:
        a.gpu_gib = 10.
    vals = (a.gpu_gib, a.ram_gib, a.link_gb_s, a.storage_gb_s, a.target_tps)
    require(all(math.isfinite(v) and 0 <= v <= 1e6 for v in vals) and min(a.gpu_gib, a.link_gb_s, a.storage_gb_s, a.target_tps) > 0, 'invalid scenario')
    size, tensors = model_catalog(a.model)
    batches = read_trace(a.trace, size, tensors)
    require(1 <= a.fixture_groups <= 32, 'fixture group limit')
    if a.fabric_fixture:
        require(a.fabric_fixture.resolve() not in (a.model.resolve(), a.trace.resolve()), 'fixture would overwrite input')
        write_fabric_fixture(a.fabric_fixture, size, tensors, batches, a.fixture_tensor, a.fixture_groups)
    page = None
    if a.page_range:
        tensors, batches, page = page_scope(tensors,batches,a.page_range)
        print('rax_expert_page_budget', 'layers='+a.page_range, 'tensors='+str(page['tensors']),
              'original_bytes='+str(page['original_bytes']), 'observed_unique_experts='+str(page['observed_unique_experts']),
              'observed_no_eviction_bytes='+str(page['observed_no_eviction_bytes']),
              'observed_no_eviction_mib='+str(page['observed_no_eviction_mib']),
              'rounded_budget_saving_bytes='+str(page['rounded_budget_saving_bytes']),
              'live_budget_saves_payload='+str(page['live_budget_saves_payload']).lower(),
              'trace_only=yes stock_gpu_placement_verified=no')
    sizes = {(name, e): t['expert_bytes'] for name, t in tensors.items() for e in range(t['experts'])}
    g, r = int(a.gpu_gib * GIB), int(a.ram_gib * GIB)
    if page and auto_gpu:
        g = page['observed_no_eviction_mib'] * (1 << 20)
    train = [b for b in batches if b[0][0] == 0]; test = [b for b in batches if b[0][0] == 1]
    peak_batch = max(sum(sizes[k] for k in keys) for _, keys in batches)
    require(g >= peak_batch, 'GPU expert budget below maximum batch')
    pins = select_pins(train, sizes, g - peak_batch)
    policies = [('lru_all', batches, set()), ('lru_heldout_cold', test, set()), ('trained_lazy_pins_heldout_cold', test, pins)]
    policies = [(name, seq, locked, False) for name, seq, locked in policies]
    if sum(sizes.values()) <= r:
        policies += [('lru_all_warm_ram', batches, set(), True), ('lru_heldout_warm_ram', test, set(), True)]
    reports = {}
    for name, seq, locked, warm in policies:
        m = scenario(replay(seq, sizes, g, r, locked, warm_ram=warm), a.link_gb_s * 1e9, a.storage_gb_s * 1e9, a.target_tps)
        reports[name] = m
        print('rax_expert_cache', 'policy=' + name, 'tokens=' + str(m['tokens']),
              'mean_upload_MB=' + f"{m['mean_upload_bytes_per_token']/1e6:.3f}",
              'mean_source_MB=' + f"{m['mean_source_bytes_per_token']/1e6:.3f}",
              'gpu_byte_hit_rate=' + f"{m['gpu_byte_hit_rate']:.6f}",
              'required_gpu_byte_hit_rate=' + f"{m['required_gpu_byte_hit_rate']:.6f}",
              'optimistic_transfer_only_tps=' + str(m['optimistic_transfer_only_tps']),
              'mean_transfer_budget_pass=' + str(m['mean_transfer_budget_pass']).lower(),
              'startup_ram_preload_MB=' + f"{m['startup_ram_preload_bytes']/1e6:.3f}",
              'gpu_evictions=' + str(m.get('gpu_evictions',0)))
    best = min(('lru_heldout_cold', 'trained_lazy_pins_heldout_cold'), key=lambda k: (max(reports[k]['mean_upload_bytes_per_token']/(a.link_gb_s*1e9), reports[k]['mean_source_bytes_per_token']/(a.storage_gb_s*1e9)), reports[k]['upload_bytes'], reports[k]['source_read_bytes']))
    report = dict(format='RMP1', model_file_bytes=size, identity='extent_and_geometry_only', tensors=tensors,
                  expert_storage_bytes=sum(t['stored_bytes'] for t in tensors.values()), max_group_bytes=peak_batch,
                  gpu_expert_budget_bytes=g, ram_expert_budget_bytes=r, assumed_link_GBps=a.link_gb_s,
                  assumed_storage_GBps=a.storage_gb_s, target_tps=a.target_tps, reports=reports,
                  selected_heldout_scenario=best, trained_pins=sorted(pins), physical_traffic_measured=False,
                  production_enabled=False, page_scope=page)
    if a.json:
        require(a.json.resolve() not in (a.model.resolve(), a.trace.resolve()), 'output would overwrite input')
        with a.json.open('x', encoding='utf-8') as f:
            json.dump(report, f, indent=2, allow_nan=False); f.write('\n')
    print('rax_expert_cache_plan=yes tensors=' + str(len(tensors)), 'records=' + str(len(batches)),
          'max_group_bytes=' + str(peak_batch), 'selected_heldout_scenario=' + best,
          'physical_traffic_measured=no production_enabled=no')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f'rax_expert_cache_plan: {exc}') from None
