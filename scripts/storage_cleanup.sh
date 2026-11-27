#!/usr/bin/env bash
# Delete the stale and superseded directories named in docs/decisions/storage-inventory-2026-10-10.md.
# Usage: scripts/storage_cleanup.sh          print what each group would delete, delete nothing
#        scripts/storage_cleanup.sh --yes    the same, then ask once per group and delete on "yes"
# Paths are relative to $FLYBRAIN_DATA (default ~/data/flybrain); MLflow runs and records are not touched.
set -euo pipefail
root=${FLYBRAIN_DATA:-$HOME/data/flybrain}
armed=no
[ "${1:-}" = "--yes" ] && armed=yes

# Group 1: stale- or zz- names, partial runs, the pickle-only encoder run, the first T4.S-flicker caches.
g1=(
  derived/openloop_pilot/stale-a1a1aa2675862a68
  derived/E1_engine_gate/stale-predictions-hung_20261009T225458
  derived/benchmark_standin/stale-a8e5df2d68836609
  derived/D1_gates/zz-recheck-lattice
  figures/D1_gates/zz-recheck-lattice
  figures/D1_gates/zz-recheck2-lattice
  derived/range_encoders/17739e456a60dfab
  figures/E6_encoders/17739e456a60dfab
  derived/frontend_cache/68d9cf1e77830221/*/T4.S-flicker
)
# Group 2: runs, figures and movies the records call superseded (first runs, smokes, earlier drawings).
g2=(
  derived/openloop_pilot/361533f973205254
  derived/openloop_pilot/c72bfc882fb4fcfb
  derived/openloop_pilot/fcc45f8d1ec152b8
  derived/closed_loop/20261010T003813Z
  derived/closed_loop/20261010T003930Z
  derived/closed_loop/20261010T004120Z
  derived/closed_loop/20261010T004241Z
  derived/closed_loop/20261010T010342Z
  derived/closed_loop_bundle/fa4848d3e398cca7
  derived/closed_loop_scores/9baedac3e7de53f4
  figures/E3_closedloop/20261010T004241Z
  figures/E3_closedloop/20261010T010342Z
  figures/E3_closedloop/scores-9baedac3e7de53f4
  animations/E3-closedloop/20261010T004241Z
  animations/E3-closedloop/20261010T010342Z
  derived/twin_gate/b5a3f3230464a9f9
  figures/wp2-twin-gate/b5a3f3230464a9f9
  derived/t4_conditions/3f42dd5faca50c5e
  derived/t4_conditions/95f64bc03f82c478
  figures/E3_pilot/e3-t4-conditions-3f42dd5faca50c5e
  figures/E3_pilot/e3-t4-conditions-95f64bc03f82c478
  derived/range_encoders/8744f094359ab8d9
  figures/E6_encoders/8744f094359ab8d9
  derived/render_parity/95e42e4866c75d26
  derived/render_parity/08d924f4017a6a2b
  derived/render_parity/7317296469ccda48
  figures/wp2-twin/render-parity-95e42e4866c75d26
  figures/wp2-twin/render-parity-08d924f4017a6a2b
  figures/wp2-twin/render-parity-7317296469ccda48
  derived/E7_il/132e562cf8f33897
  derived/E7_il/71f8f0b40a551b19
  figures/E7_il/e7-il-132e562cf8f33897
  figures/E7_il/e7-il-71f8f0b40a551b19
  figures/E7_il/e7-il-71f8f0b40a551b19-figures-v2
  figures/D2_pilot/d2-leak-checks-d6c34e5e924d6a4e
  figures/E5_lesions/e5-lesions-smoke-restat-3d87046bc3a4f709
)
# Group 3: ladder/0.2 instances (32, no record or MLflow run names one) and the ladder/0.2 floor table.
g3=(
  derived/ladder_floor/3341ad2a07c8f00a
  derived/ladder/N1/{102e05085ae88f74,183f6366d0d6f03e,343bd3a11f0325e9,3de0cddfc44acded,4e4247393fe59fde}
  derived/ladder/N1/{aebeb1b3a085d087,b0ab8dfb3ac70f85,b1bb2a48bc2ce75f,d232eb6dde04efba,e613b8a0fd4d6ee9}
  derived/ladder/N3s/{00dd7af150a8e0ca,406524b99d98649a,419b76e7caadded3,63a9a8e05cb55080,9480a5b17557ad24}
  derived/ladder/N3s/{a5834ff081b6fa18,ca9dff9521757536,cff714990e3ea123,e7c585dac7a78ed7,edef4e34b0de05c3}
  derived/ladder/N5/{2593c8223331147f,651e7ad9760742c4,6bdc853bfd551634,9ee2d8d8162b0db3,c2861b9a56602a89}
  derived/ladder/N5/{cf2d904bacc154ae,d3f17ea92a91ad96,dbe6e226a62bebdf,dd499ef7c12fabb7,f5b8ae142e8bf987}
  derived/ladder/identity/{61c4e792b439bfd0,8304afb0eed7ca9e}
)

run_group() {  # run_group NAME PATH...: list the paths, then delete them after a "yes" when armed
  local name=$1 p f found=()
  shift
  echo "== $name"
  for p in "$@"; do
    for f in $root/$p; do
      [ -e "$f" ] || { echo "   absent  $f"; continue; }
      [ -L "$f" ] && { echo "   symlink, skipped  $f"; continue; }
      echo "   $(du -sh -- "$f" | cut -f1)  $f"
      found+=("$f")
    done
  done
  [ ${#found[@]} -gt 0 ] || { echo "   0 directories"; return; }
  echo "   ${#found[@]} directories, $(du -sch -- "${found[@]}" | tail -1 | cut -f1)"
  if [ "$armed" = yes ]; then
    read -r -p "Delete $name? Type yes: " answer
    if [ "$answer" = yes ]; then
      rm -rf -- "${found[@]}"
      echo "   deleted"
    else
      echo "   kept"
    fi
  fi
}

run_group "group 1: stale, partial, unloadable" "${g1[@]}"
run_group "group 2: superseded runs, figures, movies" "${g2[@]}"
run_group "group 3: ladder/0.2 instances" "${g3[@]}"
[ "$armed" = yes ] || echo "Nothing deleted; run with --yes to be asked per group."
