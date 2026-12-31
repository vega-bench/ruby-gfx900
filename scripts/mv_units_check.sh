#!/bin/bash
# scripts/mv_units_check.sh OLD NEW [--gone FILE]: do two source trees build the same matvec kernels?
#   OLD, NEW     source trees, each configured (scripts/build.sh, or any cmake -G Ninja run into TREE/build)
#   --gone FILE  the kernels NEW is meant to have dropped, one mangled name a line: exactly these may be missing
# Every src/kernels/mv*.hip and src/kernels/mv/*.hip of build.ninja is compiled to device assembly with its own flags, then
# each kernel's code, its .amdhsa_ block and resource symbols, its metadata and the constant tables it reads are compared by
# name. Only what depends on a function's place in its file is normalised: the numbers of the .LBB / .LJTI / .Lfunc labels,
# and comments. The units' k_unit kernels (mv_common.cuh) are never launched and are left out.
# Fails on a changed, missing, added or twice defined kernel. The lists go to NEW/build/mv_units/{changed,missing,added}.txt.
# No GPU needed. Assembly is kept in TREE/build/mv_units and reused: delete it, or set G9_CHECK_FRESH=1, after an edit.
# Without ROCm on the host it runs in the build image (as scripts/build.sh: G9_BUILD_IMAGE, G9_IMAGE, ruby-dev).
# G9_CHECK_JOBS: compiles at once (default 8).
set -e
[ $# -ge 2 ] || { sed -n 2,12p "$0"; exit 1; }
OLD=$(realpath "$1"); NEW=$(realpath "$2"); shift 2
GONE=
while [ $# -gt 0 ]; do case $1 in --gone) GONE=$(realpath "$2"); shift 2;; *) echo "unknown argument $1"; exit 1;; esac; done
CXX=/opt/rocm/llvm/bin/clang++
if [ ! -x $CXX ]; then
  SELF=$(realpath "$0"); V=(-v "$OLD:$OLD" -v "$(dirname "$SELF"):$(dirname "$SELF"):ro")
  [ "$NEW" = "$OLD" ] || V+=(-v "$NEW:$NEW")
  A=("$OLD" "$NEW")
  [ -z "$GONE" ] || { V+=(-v "$GONE:/gone.txt:ro"); A+=(--gone /gone.txt); }
  exec docker run --rm --user "$(id -u):$(id -g)" "${V[@]}" -e G9_CHECK_JOBS -e G9_CHECK_FRESH \
    "${G9_BUILD_IMAGE:-${G9_IMAGE:-ruby-dev}}" bash "$SELF" "${A[@]}"
fi

asm() {   # one source of the tree -> build/mv_units/NAME.s
  local tree=$1 src=$2 out=$1/build/mv_units/$(basename "$2" .hip).s f
  [ -s "$out" ] && return 0
  f=$(awk -v s=" $src " '$1 == "build" && index($0 " ", s) { f = 1; next }
                         f && /^  (DEFINES|FLAGS|INCLUDES) = / { sub(/^  [A-Z]+ = /, ""); printf "%s ", $0 } f && /^$/ { exit }' "$tree/build/build.ninja")
  [ -n "$f" ] || { echo "no compile flags for $src"; return 1; }
  # shellcheck disable=SC2086
  (cd "$tree/build" && $CXX $f -x hip --cuda-device-only -S -o "$out.tmp" "$src") && mv "$out.tmp" "$out"
}
export -f asm; export CXX

for t in "$OLD" "$NEW"; do
  [ -f "$t/build/build.ninja" ] || { echo "$t/build is not configured"; exit 1; }
  [ "${G9_CHECK_FRESH:-0}" = 0 ] || rm -rf "$t/build/mv_units"
  mkdir -p "$t/build/mv_units"
  grep -oE "^build [^:]*: HIP_COMPILER[^ ]* [^ ]*/src/kernels/(mv[^/ ]*|mv/[^/ ]*)\.hip " "$t/build/build.ninja" | awk '{ print $4 }' | sort -u > "$t/build/mv_units/sources"
  [ -s "$t/build/mv_units/sources" ] || { echo "no matvec sources in $t/build/build.ninja"; exit 1; }
  xargs -P "${G9_CHECK_JOBS:-8}" -I{} bash -c 'asm "$0" "$1"' "$t" {} < "$t/build/mv_units/sources"
done

python3 - "$OLD" "$NEW" "$GONE" <<'PY'
import hashlib, os, re, subprocess, sys

LABEL = re.compile(r'\.L(BB|JTI|func_begin|func_end|tmp|pcrel_|pseudo_)\w*')
WORD = re.compile(r'[A-Za-z_$.][\w$.]*')

def kernels(path):
    """name -> [text parts], from one assembly file"""
    lines = [l.split(';', 1)[0].rstrip() if '"' not in l else l.rstrip() for l in open(path)]
    names = {l.split()[1] for l in lines if l.startswith('\t.amdhsa_kernel ')}
    part = {n: [] for n in names}
    data, cur, tab, hsa = {}, None, None, None
    meta, entry = False, None
    for l in lines:
        s = l.strip()
        if s == '.amdgpu_metadata': meta = True; continue
        if s == '.end_amdgpu_metadata': meta = False; entry = None; continue
        if meta:                                       # YAML: "  - .agpr_count: .." opens a kernel, "    .symbol: 'x.kd'" names it
            if l.startswith('  - '): entry = [l[4:]]
            elif entry is not None and l.startswith('    '): entry.append(l[4:])
            else: entry = None
            if entry and s.startswith('.symbol:'):
                n = s.split(None, 1)[1].strip('\'"')
                part[n[:-3]].append(entry)             # the list object: later lines of the entry still land in it
            continue
        if not s: continue
        if s.startswith('.amdhsa_kernel '): hsa = s.split()[1]; part[hsa].append(s); continue
        if hsa:
            part[hsa].append(s)
            if s == '.end_amdhsa_kernel': hsa = None
            continue
        if s.startswith('.set '):                      # resource symbols (name.num_vgpr, ..) of a kernel
            n = re.sub(r'^\.L', '', s[5:].split(',')[0].strip()).rsplit('.', 1)[0]
            if n in names: part[n].append(s)
            continue
        m = re.match(r'([A-Za-z_$][\w$.]*):$', s)
        if m:
            cur = m[1] if m[1] in names else None
            tab = None if cur else m[1]
            if tab: data[tab] = []
            continue
        if s.startswith('.size'): cur = tab = None; continue
        if cur and not re.match(r'\.(section|text|p2align|type|globl|weak|protected|hidden)\b', s): part[cur].append(s)
        elif tab and not re.match(r'\.(section|text|type|globl|weak|protected|hidden)\b', s): data[tab].append(s)
    return part, data

def norm(lines, data):
    """hash; labels renumbered by first use, a table's name with its contents"""
    ids, h = {}, hashlib.sha256()
    for l in lines:
        l = LABEL.sub(lambda m: ids.setdefault(m[0], '.L%d' % len(ids)), l)
        h.update(re.sub(r'\s+', ' ', l).encode() + b'\n')
        for w in WORD.findall(l):
            if w in data: h.update(('%s=%s\n' % (w, hashlib.sha256('\n'.join(data[w]).encode()).hexdigest())).encode())
    return h.hexdigest()

def tree(root):
    d, where, twice = {}, {}, []
    for src in open(root + '/build/mv_units/sources'):
        unit = os.path.basename(src.strip())[:-4]
        part, data = kernels('%s/build/mv_units/%s.s' % (root, unit))
        for n, p in part.items():
            if '6k_unit' in n: continue
            flat = [x for e in p for x in ([e] if isinstance(e, str) else sorted(e))]
            if not any(isinstance(e, list) for e in p) or not any(isinstance(e, str) and e.startswith('s_endpgm') for e in p):
                sys.exit('%s: %s has no code or no metadata: does this script still read this compiler\'s assembly?' % (unit, n))
            if n in d: twice.append('%s: %s and %s' % (n, where[n], unit))
            d[n], where[n] = norm(flat, data), unit
    return d, where, twice

old, new, gone = sys.argv[1:4]
a, wa, _ = tree(old)
b, wb, twice = tree(new)
want = set(open(gone).read().split()) if gone else set()
missing, added = sorted(set(a) - set(b)), sorted(set(b) - set(a))
changed = sorted(n for n in a if n in b and a[n] != b[n])
for name, l in (('missing', missing), ('added', added), ('changed', changed)):
    open('%s/build/mv_units/%s.txt' % (new, name), 'w').write(''.join(n + '\n' for n in l))

def show(title, l, w):
    if not l: return
    out = subprocess.run(['c++filt'], input='\n'.join(l[:10]), capture_output=True, text=True).stdout.split('\n')
    print('%s:' % title)
    for n, d in zip(l[:10], out): print('  %s: %s' % (w[n], re.split(r'(?<=>)\(', d.removeprefix('void '))[0][:150]))
    if len(l) > 10: print('  .. %d more' % (len(l) - 10))

not_meant, still = [n for n in missing if n not in want], sorted(want & set(b))
units = lambda r: sum(1 for _ in open(r + '/build/mv_units/sources'))
print('old: %d kernels in %d units, new: %d in %d' % (len(a), units(old), len(b), units(new)))
print('same %d, changed %d, missing %d (%d meant), added %d, defined twice %d' %
      (len(a) - len(missing) - len(changed), len(changed), len(missing), len(missing) - len(not_meant), len(added), len(twice)))
show('changed', changed, wb); show('missing', not_meant, wa); show('added', added, wb); show('meant to be gone', still, wb)
for t in twice[:10]: print('twice: ' + t)
bad = changed or not_meant or added or twice or still
print('FAIL' if bad else 'OK: every kernel is the same machine code')
sys.exit(1 if bad else 0)
PY
