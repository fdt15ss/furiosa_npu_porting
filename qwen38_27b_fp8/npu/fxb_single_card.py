"""Run SDK 2026.5.0b3 `fxb build` for Qwen3.8-27B (official block FP8) on one RNGD card (8 PE) without changing SDK files.

Copy of qwen35_9b_fp8/npu/fxb_single_card.py. Qwen3.8-27B has the same config as Qwen3.6-27B, so the furiosa-llm
registry already picks the Qwen3.6-27B-FP8 kernels (qwen3_6_27b_w8fa8fdkv16_*) at the right size. The MODEL_CONFIG
overlay below is kept so the kernels are generated from the checkpoint's own config.json (a no-op for this model).
GDN_SNAP_F32=1 (build_fxb.sh default here) keeps the qwen36_fp8 f32 in-loop SSM snapshots, which compile at Hv=48;
GDN_SNAP_F32=0 uses the bf16-snapshot workaround that the 9B needed. GDN_CONV_FIX=1 (default) applies the
conv-snapshot fix found on the 9B.

The patches apply only inside this process:
  - one chip: num_chip=1, no Chip hints, all_reduce becomes reshape, T=1 rotary tiled to T=2, T=8 rope interleave at T=16
  - SDK 2026.5 on the 2026.4 kernel package: furiosa.megakernels alias, kernel shim,
    compiler option filter, f32 g/beta/SSM to match the runtime
  - DUAL=1 (two RNGD cards, 16 PE, build with -tp 16): num_chip=2 instead of the official 4. One RNGD card is one
    chip, so the compiler sees 2 chips and rejects the 4-chip kernels ("inter_chip_axes.volume() (4) !=
    global_config().num_chips() (2)", 2026-11-29). Chip hints and all_reduce are kept, token sharding is off as on one
    card (the t_shard kernels give NaN at 2 chips), and the vision builders get num_chips=2 too; every other patch still applies
  - TCL_DUMP=<dir> writes each generated kernel's TCL there (to check the patches without compiling)
  - vision buckets above VIS_MAX (default 256) reuse the VIS_MAX kernel, gdn_decode above DEC_MAX (default 1) reuses it, gdn_prefill above GDN_MAX_SEQ (default 256) reuses it
"""
import importlib,inspect,os,pkgutil,re,sys
import furiosa.kernels.qwen3_5 as pk
from furiosa.tcl import Kernel
# SDK 2026.5 looks kernels up in furiosa.megakernels, which is not published; point it at furiosa.kernels.
import types
_mk=types.ModuleType('furiosa.megakernels'); _mk.__path__=[]; _mk.qwen3_5=pk
pk.COMPONENT_MODULES=('furiosa.kernels.qwen3_5',)
sys.modules['furiosa.megakernels']=_mk; sys.modules['furiosa.megakernels.qwen3_5']=pk
THR=100000
# The 27B entries build every kernel from QWEN3_6_27B_HF_CONFIG; overlay the checkpoint config (MODEL_CONFIG).
import json as _json
import furiosa.kernels.qwen3_5.qwen3_6_27b as _e27
# Overlay onto the 27B config so keys only the kernel copy carries (output_gate_type, ...) stay.
import copy as _copy
_new=_json.load(open(os.environ['MODEL_CONFIG']))
_cfg=_copy.deepcopy(_e27.QWEN3_6_27B_HF_CONFIG)
for _k,_v in _new.items():
    if isinstance(_v,dict) and isinstance(_cfg.get(_k),dict) and _k!='quantization_config': _cfg[_k].update(_v)
    else: _cfg[_k]=_v
_e27.QWEN3_6_27B_HF_CONFIG=_cfg
_t=_cfg['text_config']
print('hf_config from',os.environ['MODEL_CONFIG'],{k:_t[k] for k in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','linear_num_value_heads')},
      'vision out',_cfg['vision_config']['out_hidden_size'],file=sys.stderr)
mods=[importlib.import_module('furiosa.kernels.qwen3_5.'+m.name) for m in pkgutil.iter_modules(pk.__path__) if not m.ispkg]
def set_default(fn,name,val):
    if not inspect.isfunction(fn) or not fn.__defaults__: return 0
    sg=inspect.signature(fn,follow_wrapped=False)
    pos=[q for q in sg.parameters.values() if q.default is not inspect._empty and q.kind in(q.POSITIONAL_ONLY,q.POSITIONAL_OR_KEYWORD)]
    d=list(fn.__defaults__);n=0
    for i,q in enumerate(pos):
        if q.name in name: d[i]=val;n+=1
    fn.__defaults__=tuple(d);return n
DUAL=os.environ.get('DUAL')=='1'
CHIPS=2 if DUAL else 1
# Token-sharded (*_t_shard) prefill kernels at num_chip=2 compile and run but give NaN logits from the first token
# (2026-11-30); with the broadcast kernels, as on one card, TP2 matches the CPU. DUAL_TSHARD=1 brings them back.
NO_TSHARD=(not DUAL) or os.environ.get('DUAL_TSHARD')!='1'
print(f'DUAL (2 cards, num_chip={CHIPS})' if DUAL else 'single card (num_chip=1)',file=sys.stderr)
# The qwen3_6_27b module keeps NUM_CHIP=4: it only compares num_chip with it to pick the tuned 4-chip
# random_sample tile table, which does not apply to 1 or 2 chips.
patch_mods=list(mods)
if DUAL:
    # Single card leaves the vision builders at 4 (Chip hints are stripped there, so the axis is not a chip axis).
    import furiosa.kernels.qwen3_vl.optimized.entry_function as _vle
    patch_mods.append(_vle)
c=0
for mod in patch_mods:
    if hasattr(mod,'NUM_CHIP') and not mod.__name__.endswith('qwen3_6_27b'): mod.NUM_CHIP=CHIPS
    if NO_TSHARD and hasattr(mod,'DEFAULT_TOKEN_SHARD_THRESHOLD'): mod.DEFAULT_TOKEN_SHARD_THRESHOLD=THR
    for f in list(vars(mod).values()):
        if not inspect.isfunction(f): continue
        ch=[f]
        while hasattr(ch[-1],'__wrapped__'): ch.append(ch[-1].__wrapped__)
        for fn in ch:
            c+=set_default(fn,('num_chip','num_chips'),CHIPS)
            if NO_TSHARD: c+=set_default(fn,('token_shard_threshold',),THR)
print('patched defaults',c,file=sys.stderr)

# With DUAL the Chip hints stay, so a statement may end in ` @ context(\n ... operator = { Chip: X }\n    )`.
CTX=r'(?: @ context\(\n.*?\n    \))?'
def tile_rotary(s):
    """T=1 full_in: compute the rotary section at T=2, keep the first token."""
    s,n=re.subn(r'^    rope_val(: \[Three, T, Dhr, Ry, Rx\]/bf16 = gather\(rope_table_logical, position_ids_logical, Re\)'+CTX+r')\n',
     lambda m:f'    rope_val0{m[1]}\n    T2: Axis = 2\n    rope_val: [Three, T2, Dhr, Ry, Rx]/bf16 = concat([rope_val0, rope_val0])\n',s,count=1,flags=re.M|re.S)
    assert n==1,'tile_rotary: rope_val gather not found'
    s=s.replace('rope_val_il: [T, Dhr, Ry, Rx]','rope_val_il: [T2, Dhr, Ry, Rx]')
    s=s.replace('dpe.exec(%0,%1 -> [T, Dhr, Ry, Rx])\n        write.to([T, Dhr, Ry, Rx]/bf16)','dpe.exec(%0,%1 -> [T2, Dhr, Ry, Rx])\n        write.to([T2, Dhr, Ry, Rx]/bf16)')
    for suf,H in (('','Hq'),('_1','Hkv')):
        o,i=f'{H}_OUTER',f'{H}_INNER'
        m=re.search(rf'    xr_rot{suf}: .*?\n    \)({CTX})\n',s,re.S)
        assert m,f'tile_rotary: xr_rot{suf} not found'
        s=s.replace(m[0],f'''    xr_c{suf}t: [T2, {o}, {i}, Rx, Dhr]/bf16 = concat([xr_c{suf}, xr_c{suf}])
    xr_rot{suf}t: [T2, {o}, {i}, Ry, Dhr]/bf16 = tk.EinsumByDpe(
        %0 = read(xr_c{suf}t)
        %1 = read(rope_val_il)
        %2 = dpe.exec(%0,%1 -> [T2, {o}, {i}, Ry, Dhr])
        write.to([T2, {o}, {i}, Ry, Dhr]/bf16)
    ){m[1]}
    xr_rot{suf}: [T, {o}, {i}, Ry, Dhr]/bf16 = slice(xr_rot{suf}t, T2, 0)
''')
    assert 'T2: Axis = 2' in s and 'rope_val_il: [T2' in s,'tile_rotary: partial rewrite'
    return s
def pad_rope(s):
    """T=8 full_in: the rope_val_il einsum has no lowering tactic at T=8 (T=4 and 128 compile), so compute it at 2T and slice."""
    old=r'''    rope_val_il: \[T, Dhr, Ry, Rx\]/bf16 = tk\.EinsumByDpe\(
        %0 = read\(rope_val\)
        %1 = read\(interleave_matrix\)
        %2 = dpe\.exec\(%0,%1 -> \[T, Dhr, Ry, Rx\]\)
        write\.to\(\[T, Dhr, Ry, Rx\]/bf16\)
    \)('''+CTX+r''')
'''
    T=int(re.search(r'def full_in_broadcast<[^>]*\bT=(\d+)\b',s)[1])
    new=lambda m:f'''    TP: Axis = {2*T}
    rope_val_p: [Three, TP, Dhr, Ry, Rx]/bf16 = concat([rope_val, rope_val])
    rope_val_il_p: [TP, Dhr, Ry, Rx]/bf16 = tk.EinsumByDpe(
        %0 = read(rope_val_p)
        %1 = read(interleave_matrix)
        %2 = dpe.exec(%0,%1 -> [TP, Dhr, Ry, Rx])
        write.to([TP, Dhr, Ry, Rx]/bf16)
    ){m[1]}
    rope_val_il: [T, Dhr, Ry, Rx]/bf16 = slice(rope_val_il_p, TP, 0)
'''
    s,n=re.subn(old,new,s,count=1,flags=re.S)
    assert n==1,'pad_rope: rope_val_il einsum not found'
    return s
def strip_cfg(s):
    """Drop compiler options that the 2026.5 compiler no longer accepts."""
    import json
    def f(m):
        c=json.loads(m[1])
        for k in ('allow_hp_lowering','lowering_mode','apply_adaptive_einsum_by_pattern','enable_vrf_half_mode'): c.pop(k,None)
        if isinstance(c.get('partial_sum_policy'),dict): c['partial_sum_policy']=next(iter(c['partial_sum_policy']))
        return '@compiler_config('+json.dumps(c,indent=2)+')'
    return re.sub(r'@compiler_config\((\{.*?\n\})\)',f,s,flags=re.S)
def to_f32(s,names):
    """Retype the declaration of each named tensor from bf16 to f32 (first type on its line)."""
    for n in names:
        s=re.sub(rf'^(\s*{n}: [^=\n]*?)/bf16',r'\1/f32',s,flags=re.M)
    return s
def write_f32(s,n):
    """Retype a block tensor and its write.to line."""
    return re.sub(rf'(^\s*{n}: [^=\n]*?)/bf16( = tk\.\w+\(.*?write\.to\([^\n]*?)/bf16',r'\1/f32\2/f32',s,count=1,flags=re.S|re.M)
def gdn_f32(s):
    """SDK 2026.5 runtime passes g, beta and the SSM cache as f32; 2026.4 kernels declare bf16."""
    if 'def lin_in_broadcast<' in s:
        s=write_f32(write_f32(s,'beta_b'),'g_b')
        s=to_f32(s,('_t2','_t3','beta_b_1','g_b_1'))
        m=re.search(r'^\) -> .*$',s[s.index('def lin_in_broadcast<'):],re.M); hdr=m[0]; p=hdr.split('dram(')
        for i in (3,4): p[i]=p[i].replace('/bf16','/f32',1)
        s=s.replace(hdr,'dram('.join(p))
    if 'def gdn_decode<' in s:
        i=s.index('def gdn_decode<'); h,t=s[:i],s[i:]
        t=to_f32(t,('g','beta','ssm_cache','ssm_state','g_bh','beta_bh','ssm_bh','ssm_new','ssm_cache_new'))
        t=write_f32(t,'ssm_new_bh')
        t=re.sub(r'^(\s*_: \[Mc, Hv, Dhk, Dhv\])/bf16( = copy\(src=ssm_cache_new)',r'\1/f32\2',t,flags=re.M)
        s=h+t
    if 'def gated_delta_prefill<' in s:
        i=s.index('def gated_delta_prefill<'); h,t=s[:i],s[i:]
        t=to_f32(t,('g','beta','ssm_cache','state0_b','state_h','g_r','beta_r','ssm_cache_new'))
        if os.environ.get('GDN_SNAP_F32')=='1':
            # qwen36_fp8 (27B): f32 per-chunk snapshots inside the loop.
            t=to_f32(t,('snaps_hv',))
            t=write_f32(t,'snap_state')
            t=t.replace('[Nc, Ho, Hi, Dhk, Dhv]/bf16','[Nc, Ho, Hi, Dhk, Dhv]/f32')
        else:
            t=snap_bf16(t)
        t=re.sub(r'^(\s*_: \[Mc, Hv, Dhk, Dhv\])/bf16( = copy\(src=ssm_cache_new)',r'\1/f32\2',t,flags=re.M)
        s=h+t
    return s
def snap_bf16(t):
    """Qwen3.5-9B (Hv=32): with f32 snapshots the compiler fails with 'loop-carried state aliases a
    dynamically-addressed IndexAccess output' (27B with Hv=48 compiles). Keep the in-loop snapshots bf16,
    as the 2026.4 kernel declares them, and cast to the f32 cache once after the loop. The carried state stays f32."""
    old='    snaps_hv: [Nc, Hv, Dhk, Dhv]/bf16 = reshape(snaps_ssm_result)\n'
    assert old in t, 'gated_delta_prefill: snaps_hv reshape not found'
    return t.replace(old,'''    snaps_hv_b: [Nc, Hv, Dhk, Dhv]/bf16 = reshape(snaps_ssm_result)
    snaps_hv: [Nc, Hv, Dhk, Dhv]/f32 = tk.TensorOperation(
        %0 = read(
            snaps_hv_b,
            typecast_to=f32,
        )
        write.to([Nc, Hv, Dhk, Dhv]/f32)
    )
''')
def fix(s):
    if not DUAL:
        s=re.sub(r'\s*@ context\(\s*operator = \{ Chip: \w+ \}\s*\)','',s)
        s=re.sub(r'\n\s*operator = \{ Chip: \w+ \},','',s)
        s=re.sub(r'= all_reduce\((\w+), \w+\)',r'= reshape(\1)',s)
    s=gdn_f32(strip_cfg(s))
    if 'def full_in_broadcast<' in s and re.search(r'def full_in_broadcast<[^>]*\bT=1\b',s): s=tile_rotary(s)
    if 'def full_in_broadcast<' in s and re.search(r'def full_in_broadcast<[^>]*\bT=8\b',s): s=pad_rope(s)
    return s
# gated_delta_prefill (2026.4) stores the last Wm1 tokens of each chunk as the conv snapshot. The 2026.5 runtime
# right-pads the prompt inside the bucket, so for a prompt that does not end on a chunk boundary the snapshot the
# first decode step reads is masked padding (zeros). Measured on Qwen3.5-9B: NPU tokens equal a CPU run with the
# conv state zeroed after prefill ('대한는 서울입니다.'). Build a copy of the kernel whose snapshot for chunk c is the
# window ending at min(end_c, L), L = number of real tokens, picked by an exact 0/1 one-hot einsum from the mask.
# GDN_CONV_FIX=0 keeps the 2026.4 behaviour.
def conv_snapshot_fix():
    import importlib.util,inspect,tempfile
    # The package re-exports the entry function `gdn_prefill`, which shadows the module attribute.
    gp=sys.modules['furiosa.kernels.qwen3_5.gdn_prefill']
    ef=sys.modules['furiosa.kernels.qwen3_5.entry_function']
    src=inspect.getsource(gp)
    old='''    mixed_chunked: tcl.bf16[One, Nc, Cj, Dconv] = tcl.reshape(mixed_qkv_masked)
    conv_snap_c: tcl.bf16[One, Nc, Wm1, Dconv] = tcl.slice(mixed_chunked, Cj, Cj.size - Wm1.size, output_axis=Wm1)
'''
    new='''    T1 = tcl.Axis(int(T.size) + 1)
    Tc = tcl.Axis(int(T.size) + int(Wm1.size))
    S1 = tcl.Axis(1)
    ones_t: tcl.bf16[T] = tcl.vector([1.0] * int(T.size))
    maskf: tcl.bf16[T] = mask_zero(ones_t, mask)
    upto: tcl.bf16[Nc, T] = tcl.vector([1.0 if p < (c + 1) * chunk_size else 0.0 for c in range(num_chunks) for p in range(int(T.size))])
    mt: tcl.bf16[Nc, T] = binary_mul(upto, maskf)
    zero_c: tcl.bf16[Nc, S1] = tcl.vector([0.0] * num_chunks)
    mt_ext: tcl.bf16[Nc, T1] = tcl.concat([mt, zero_c], output_axis_at=(T1, 1))
    mt_next: tcl.bf16[Nc, T] = tcl.slice(mt_ext, T1, 1, output_axis=T)
    last_oh: tcl.bf16[Nc, T] = subf(mt, mt_next)
    xcat: tcl.bf16[One, Tc, Dconv] = tcl.concat([conv_init, mixed_qkv_masked], output_axis_at=(Tc, 1))
    xs0: tcl.bf16[One, T, Dconv] = tcl.slice(xcat, Tc, 1, output_axis=T)
    xs1: tcl.bf16[One, T, Dconv] = tcl.slice(xcat, Tc, 2, output_axis=T)
    xs2: tcl.bf16[One, T, Dconv] = tcl.slice(xcat, Tc, 3, output_axis=T)
    cw0: tcl.bf16[One, Nc, Dconv] = einsum_dpe(last_oh, xs0, [One, Nc, Dconv])
    cw1: tcl.bf16[One, Nc, Dconv] = einsum_dpe(last_oh, xs1, [One, Nc, Dconv])
    cw2: tcl.bf16[One, Nc, Dconv] = einsum_dpe(last_oh, xs2, [One, Nc, Dconv])
    cw0r: tcl.bf16[One, Nc, S1, Dconv] = tcl.reshape(cw0)
    cw1r: tcl.bf16[One, Nc, S1, Dconv] = tcl.reshape(cw1)
    cw2r: tcl.bf16[One, Nc, S1, Dconv] = tcl.reshape(cw2)
    conv_snap_c: tcl.bf16[One, Nc, Wm1, Dconv] = tcl.concat([cw0r, cw1r, cw2r], output_axis_at=(Wm1, 2))
'''
    assert old in src, 'gdn_prefill: conv snapshot block not found'
    d=tempfile.mkdtemp(prefix='gdn_prefill_fix_')
    p=os.path.join(d,'gdn_prefill_lastreal.py'); open(p,'w').write(src.replace(old,new))
    spec=importlib.util.spec_from_file_location('gdn_prefill_lastreal',p); m=importlib.util.module_from_spec(spec)
    sys.modules['gdn_prefill_lastreal']=m; spec.loader.exec_module(m)
    ef.gdn_prefill_edsl=m.gated_delta_prefill
    print('gdn_prefill: conv snapshot from last real tokens ->',p,file=sys.stderr)
if os.environ.get('GDN_CONV_FIX','1')=='1': conv_snapshot_fix()
orig=Kernel.from_edsl.__func__
TCL_DUMP=os.environ.get('TCL_DUMP')
_dumped={}
def from_edsl(cls,*a,**k):
    r=orig(cls,*a,**k)
    new=fix(r.dsl)
    if new!=r.dsl:
        object.__setattr__(r,'dsl',new)
    if TCL_DUMP:
        os.makedirs(TCL_DUMP,exist_ok=True)
        n=re.sub(r'\W','_',str(getattr(r,'name','kernel'))); i=_dumped[n]=_dumped.get(n,0)+1
        open(os.path.join(TCL_DUMP,f'{n}_{i}.tc'),'w').write(new)
    return r
Kernel.from_edsl=classmethod(from_edsl)

# Decorated entries hide their defaults, so force num_chip at the public names.
import functools
import furiosa.kernels.qwen3_5.qwen3_6_27b as _m
for _mod in (_m,pk):
    for _n in dir(_mod):
        _f=getattr(_mod,_n)
        if callable(_n) or not callable(_f) or not _n.startswith(('qwen3_6_27b_','qwen3_5_','gdn_','mlp','lin_','full_','lm_head')): continue
        try: _p=inspect.signature(_f).parameters
        except (TypeError,ValueError): continue
        if 'num_chip' in _p:
            def _wrap(f):
                @functools.wraps(f)
                def g(*a,**k):
                    k['num_chip']=CHIPS
                    return f(*a,**k)
                return g
            setattr(_mod,_n,_wrap(_f))

# gdn_prefill s256 compiles on the 2026.5 compiler, but s512 needs more than the 80 GiB pod limit,
# so buckets above GDN_MAX_SEQ (default 256) reuse that kernel. build_fxb.sh caps the attention
# buckets at the same size, so the engine splits longer prompts and never selects the reused ones.
# GDN_MAX_SEQ=128 reproduces the 2026-11-07 FXB.
if True:
    import furiosa.kernels.qwen3_5.qwen3_6_27b as m
    GM=int(os.environ.get('GDN_MAX_SEQ','256'))
    def _gdn(f):
        @functools.wraps(f)
        def g(seq_len,*a,**k):
            return f(min(seq_len,GM),*a,**k)
        return g
    for _mod in (m,pk):
        for n in dir(_mod):
            if n.endswith('txt_gdn_prefill'): setattr(_mod,n,_gdn(getattr(_mod,n)))
# Vision buckets above VIS_MAX patches (default 256) reuse the VIS_MAX kernel; buckets at or below it
# get real kernels. gdn_decode batches above DEC_MAX (default 1) reuse the DEC_MAX kernel. Frames above VIS_MAX
# patches and decode batches above DEC_MAX will not work; serve_vision.py must list only the real buckets (VIS_BUCKETS).
VM=int(os.environ.get('VIS_MAX','256'))
if True:
    import furiosa.kernels.qwen3_5.qwen3_6_27b as m
    def _v(f):
        @functools.wraps(f)
        def g(batch_size,num_patches,*a,**k): return f(batch_size,min(num_patches,VM),*a,**k)
        return g
    DM=int(os.environ.get('DEC_MAX','1'))
    def _d(f):
        @functools.wraps(f)
        def g(batch_size,*a,**k): return f(min(batch_size,DM),*a,**k)
        return g
    for _mod in (m,pk):
        for n in dir(_mod):
            if '_vis_' in n and n.endswith('_block'): setattr(_mod,n,_v(getattr(_mod,n)))
            if n.endswith('txt_gdn_decode'): setattr(_mod,n,_d(getattr(_mod,n)))
# SDK 2026.5 factories must return (Kernel, metadata).
if True:
    import json
    class _Src:
        def __init__(self,n): self.n=n
        def to_json(self,*a,**k): return json.dumps({'statement_provenance':[]})
    class _Meta:
        dependencies=()
    class _Shim:
        def __init__(self,k): self._k=k; self.source=_Src(k.name)
        def __getattr__(self,n):
            return getattr(self._k,n)
    def _tup(f):
        @functools.wraps(f)
        def g(*a,**k):
            return _Shim(f(*a,**k)),_Meta()
        return g
    for _n in dir(pk):
        _f=getattr(pk,_n)
        if _n.startswith('qwen3_6_27b_') and callable(_f): setattr(pk,_n,_tup(_f))
from furiosa_llm.cli.fxb_main import main
sys.exit(main())
