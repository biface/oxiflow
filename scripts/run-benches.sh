#!/usr/bin/env bash
# =============================================================================
# run-benches.sh — measure the benchmarks of one or several states of the crate
# =============================================================================
# Builds a benchmark target for each state, checks that the host is at rest,
# then runs it, and keeps beside the results the conditions they were obtained
# in. It measures and does not compare: read a result with
# `scripts/abaques.py --source DIR/results/LABEL/criterion`.
#
# Usage:
#   scripts/run-benches.sh [OPTION]... [LABEL=REVISION[@TOOLCHAIN]]...
#   scripts/run-benches.sh --check
#
#   LABEL       name of the measurement, and of its directory
#   REVISION    tag, branch or commit; uncommitted changes are never measured
#   TOOLCHAIN   installed rustup toolchain (default: the active one)
#   Without any measurement: the current commit, under its short hash.
#   The same revision under two labels gives the noise of the host.
#
#   --bench NAME     benchmark target (default oxiflow_parallel)
#   --filter REGEX   Criterion filter (default: every case)
#   --output DIR     default: ../<repository>-benches, out of reach of
#                    `cargo clean`
#   --build          build the states and stop: to do before the host is
#                    stripped of its services
#   --check          check the host and stop
#   --quick          a few samples per case, to try a command; the figures
#                    are worth nothing and go to DIR/quick
#   --force          measure even if the host is not at rest
#   --clean          remove the source trees and builds of DIR, keep the results
#
# A host at rest:
#   - runs on mains power;
#   - has its governor or its energy preference on "performance";
#   - runs none of the services of STOPPED;
#   - spends less than MAX_BUSY % of its CPU time, over ten seconds.
# The script changes nothing on the host: stopping services is left to you.
# What cannot be read on a host is reported as unknown, and accepted.
#
# Environment:
#   FEATURES   cargo features, comma-separated (default: all of them)
#   STOPPED    services that must not run, as systemctl patterns
#   MAX_BUSY   default 3
#   WAIT       seconds given to the host to settle (default 300)
#   REST       seconds of pause before each measurement (default 60)
#
# Output, under DIR:
#   results/<label>/conditions.txt   commit, toolchain, host, dates, and the
#                                    CPU time each service took meanwhile
#   results/<label>/log.txt          output of Criterion
#   results/<label>/criterion/       its results
#   results/results.zip              all of these, without the HTML reports
#   trees/, builds/                  one source tree per commit, one target
#                                    per commit, toolchain and set of features
#
# A finished measurement is kept, an interrupted one starts again. A label
# already used for something else is refused.
#
# Exits with 1 if a measurement is incomplete, 2 on a wrong argument, a build
# error or a host that is not at rest.
# =============================================================================

set -euo pipefail
export LC_ALL=C.UTF-8

STOPPED="${STOPPED-gdm.service gdm3.service sddm.service lightdm.service docker.service containerd.service postgresql@*.service mysql.service mariadb.service apache2.service nginx.service}"
MAX_BUSY="${MAX_BUSY:-3}"
WAIT="${WAIT:-300}"
REST="${REST:-60}"
if [[ -n "${FEATURES:-}" ]]; then
    CARGO_FEATURES=(--features "$FEATURES")
else
    CARGO_FEATURES=(--all-features)
fi

die() { echo "run-benches.sh: $1" >&2; exit "${2:-2}"; }
usage() { sed -n '/^# Usage:/,/^# A host at rest/{/^# A host/d;s/^# \{0,1\}//;p}' "$0"; }
step() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

# ── Host ─────────────────────────────────────────────────────────────────────

power() {
    local supply
    for supply in /sys/class/power_supply/*; do
        [[ -r $supply/type && $(<"$supply/type") == Mains && -r $supply/online ]] || continue
        if [[ $(<"$supply/online") == 1 ]]; then echo mains; else echo battery; fi
        return
    done
    echo unknown
}

# Value of a cpufreq setting, over all the CPUs.
cpufreq() {
    local values
    values=$(cat /sys/devices/system/cpu/cpu[0-9]*/cpufreq/"$1" 2> /dev/null | sort -u | paste -sd, || true)
    echo "${values:-unknown}"
}

# Names of the running services among the given patterns (default: all).
services() {
    command -v systemctl > /dev/null || return 0
    systemctl list-units --type=service --state=running --plain --no-legend "$@" 2> /dev/null \
        | awk '{print $1}' || true
}

# Share of the CPU time spent over the given seconds, in %.
busy() {
    local before after
    before=$(head -1 /proc/stat)
    sleep "$1"
    after=$(head -1 /proc/stat)
    printf '%s\n%s\n' "$before" "$after" | awk '
        { idle = $5 + $6; total = 0; for (i = 2; i <= 9; i++) total += $i }
        NR == 1 { first_idle = idle; first_total = total }
        END { spent = total - first_total
              printf "%.1f\n", spent ? 100 * (1 - (idle - first_idle) / spent) : 0 }'
}

# What keeps the host from being at rest, one reason per line. The activity
# is measured last, and left in BUSY.
BUSY=
obstacles() {
    local governor preference running
    [[ $(power) != battery ]] || echo "it runs on battery"
    governor=$(cpufreq scaling_governor)
    preference=$(cpufreq energy_performance_preference)
    if [[ $governor != unknown && $governor != performance && $preference != performance ]]; then
        echo "its governor is '$governor' and its energy preference '$preference', not 'performance'"
    fi
    if [[ -n $STOPPED ]]; then
        # Patterns are for systemctl, not for the shell.
        set -f
        # shellcheck disable=SC2086
        running=$(services $STOPPED | paste -sd' ')
        set +f
        [[ -z $running ]] || echo "these services run: $running"
    fi
}

check_host() {
    local reasons deadline
    reasons=$(obstacles)
    deadline=$((SECONDS + WAIT))
    while :; do
        BUSY=$(busy 10)
        awk -v b="$BUSY" -v m="$MAX_BUSY" 'BEGIN { exit !(b >= m) }' || break
        if ((FORCE || CHECK || SECONDS >= deadline)); then
            reasons+="${reasons:+$'\n'}its CPUs are $BUSY % busy, the limit is $MAX_BUSY %"
            break
        fi
        echo "   CPUs $BUSY % busy, waiting"
    done
    if [[ -z $reasons ]]; then
        echo "   Host at rest: CPUs $BUSY % busy, power $(power)"
        return 0
    fi
    echo "   The host is not at rest:" >&2
    printf '   - %s\n' "${reasons//$'\n'/$'\n'   - }" >&2
    ((FORCE)) || return 1
}

# CPU time of each running service since it started: "name nanoseconds".
service_times() {
    local names
    mapfile -t names < <(services)
    ((${#names[@]})) || return 0
    systemctl show --property=Id,CPUUsageNSec "${names[@]}" 2> /dev/null \
        | awk -F= '$1 == "Id" { id = $2 }
                   $1 == "CPUUsageNSec" { cpu = $2 }
                   /^$/ { if (cpu ~ /^[0-9]+$/) print id, cpu; id = cpu = "" }
                   END { if (cpu ~ /^[0-9]+$/) print id, cpu }' || true
}

# ── Arguments ────────────────────────────────────────────────────────────────

BENCH=oxiflow_parallel
FILTER=
OUTPUT=
BUILD=0 CHECK=0 QUICK=0 FORCE=0 CLEAN=0
MEASUREMENTS=()
while (($# > 0)); do
    case "$1" in
        --bench | --filter | --output)
            [[ $# -ge 2 ]] || die "$1 needs a value"
            case "$1" in
                --bench) BENCH=$2 ;;
                --filter) FILTER=$2 ;;
                --output) OUTPUT=$2 ;;
            esac
            shift ;;
        --build) BUILD=1 ;;
        --check) CHECK=1 ;;
        --quick) QUICK=1 ;;
        --force) FORCE=1 ;;
        --clean) CLEAN=1 ;;
        -h | --help) usage; exit 0 ;;
        -*) die "unknown option $1" ;;
        *) MEASUREMENTS+=("$1") ;;
    esac
    shift
done

if ((CHECK)); then
    check_host || exit 2
    exit 0
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
git -C "$ROOT" rev-parse --git-dir > /dev/null 2>&1 || die "$ROOT is not a git repository"
OUTPUT="${OUTPUT:-$(dirname "$ROOT")/$(basename "$ROOT")-benches}"
mkdir -p "$OUTPUT"
OUTPUT="$(cd "$OUTPUT" && pwd)"

if ((CLEAN)); then
    for tree in "$OUTPUT"/trees/*/; do
        [[ -d $tree ]] || continue
        git -C "$ROOT" worktree remove --force "$tree"
    done
    rm -rf "$OUTPUT/builds"
    echo "Source trees and builds removed, results kept in $OUTPUT"
    exit 0
fi

command -v cargo > /dev/null || die "cargo not found"
RESULTS="$OUTPUT/results"
CRITERION=()
if ((QUICK)); then
    RESULTS="$OUTPUT/quick"
    CRITERION=(--quick)
fi
[[ -z $FILTER ]] || CRITERION+=("$FILTER")

# An inherited value would gather the results of several states.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR CRITERION_HOME

((${#MEASUREMENTS[@]})) || MEASUREMENTS=("$(git -C "$ROOT" rev-parse --short HEAD)=HEAD")

# Everything is resolved before anything is built.
LABELS=()
declare -A COMMIT TOOLCHAIN
for measurement in "${MEASUREMENTS[@]}"; do
    [[ $measurement == *=* ]] || die "$measurement: expected LABEL=REVISION[@TOOLCHAIN]"
    label=${measurement%%=*}
    revision=${measurement#*=}
    toolchain=
    if [[ $revision == *@* ]]; then
        toolchain=${revision##*@}
        revision=${revision%@*}
        rustup run "$toolchain" rustc --version > /dev/null 2>&1 \
            || die "toolchain $toolchain is not installed: rustup toolchain install $toolchain"
    fi
    [[ $label =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "'$label' cannot name a directory"
    [[ -z ${COMMIT[$label]:-} ]] || die "label $label given twice"
    COMMIT[$label]=$(git -C "$ROOT" rev-parse --verify --quiet --end-of-options "$revision^{commit}") \
        || die "$revision: no such commit, tag or branch"
    TOOLCHAIN[$label]=$toolchain
    LABELS+=("$label")
done

# ── Builds ───────────────────────────────────────────────────────────────────

# Runs a command with the toolchain of a measurement.
with_toolchain() {
    local label=$1
    shift
    if [[ -n ${TOOLCHAIN[$label]} ]]; then
        RUSTUP_TOOLCHAIN=${TOOLCHAIN[$label]} "$@"
    else
        "$@"
    fi
}

tree_of() { echo "$OUTPUT/trees/${COMMIT[$1]:0:12}"; }

# From the version of the compiler, not from the name of the toolchain:
# `stable` changes over time.
declare -A RUSTC
target_of() {
    local features=${FEATURES:-all}
    echo "$OUTPUT/builds/${COMMIT[$1]:0:12}-$(awk '{print $2}' <<< "${RUSTC[$1]}")-${features//[^A-Za-z0-9]/_}"
}

# cargo bench for a measurement, from its source tree.
bench() {
    local label=$1
    shift
    (
        cd "$(tree_of "$label")"
        export CARGO_TARGET_DIR
        CARGO_TARGET_DIR="$(target_of "$label")"
        with_toolchain "$label" cargo bench --locked --bench "$BENCH" "${CARGO_FEATURES[@]}" "$@"
    )
}

for label in "${LABELS[@]}"; do
    tree=$(tree_of "$label")
    if [[ ! -e $tree/.git ]]; then
        git -C "$ROOT" worktree prune
        git -C "$ROOT" worktree add --quiet --detach "$tree" "${COMMIT[$label]}"
    fi
    [[ $(git -C "$tree" rev-parse HEAD) == "${COMMIT[$label]}" && -z $(git -C "$tree" status --porcelain) ]] \
        || die "$tree has been modified: remove it with --clean"
    RUSTC[$label]=$(cd "$tree" && with_toolchain "$label" rustc --version)
    step "Building $label: $(git -C "$ROOT" log -1 --format='%h %s' "${COMMIT[$label]}"), ${RUSTC[$label]}"
    bench "$label" --no-run || die "$label cannot be built"
done

# A case is known by its name only.
first=${LABELS[0]}
NOTE=
for label in "${LABELS[@]:1}"; do
    changed=$(git -C "$ROOT" diff --name-only "${COMMIT[$first]}" "${COMMIT[$label]}" -- benches rsc Cargo.toml Cargo.lock)
    [[ -n $changed ]] || continue
    NOTE+="between $first and $label: $(paste -sd' ' <<< "$changed")"$'\n'
done
if [[ -n $NOTE ]]; then
    printf '\nThe same case may cover different work, these files differ:\n%s' "$NOTE"
fi
if ((BUILD)); then
    printf '\nBuilt. Run the same command without --build to measure.\n'
    exit 0
fi

# ── Measurements ─────────────────────────────────────────────────────────────

INHIBIT=()
if command -v systemd-inhibit > /dev/null \
    && systemd-inhibit --what=idle:sleep --why=benchmarks true < /dev/null 2> /dev/null; then
    INHIBIT=(systemd-inhibit --what=idle:sleep --why=benchmarks)
fi

# What identifies a measurement: the same label must mean the same thing.
identity() {
    echo "commit ${COMMIT[$1]}"
    echo "rustc ${RUSTC[$1]}"
    echo "features ${FEATURES:-all}"
    echo "bench $BENCH"
    echo "filter $FILTER"
}

count_results() { find "$1" -path '*/new/estimates.json' 2> /dev/null | wc -l; }

measure() {
    local label=$1 directory=$RESULTS/$1 expected obtained start
    if [[ -f $directory/identity.txt ]]; then
        diff -q "$directory/identity.txt" <(identity "$label") > /dev/null \
            || die "$directory holds another measurement: choose another label, or remove it"
        if [[ -f $directory/complete ]]; then
            step "$label: already measured, kept"
            return
        fi
    fi
    rm -rf "$directory"
    mkdir -p "$directory"
    identity "$label" > "$directory/identity.txt"

    expected=$(bench "$label" -- --list "${CRITERION[@]}" 2> /dev/null | grep -c ': benchmark$' || true)
    ((expected > 0)) || die "$label: no case matches '$FILTER'"
    step "$label: $expected cases, after $REST s of rest"
    sleep "$REST"
    check_host || die "host not at rest, nothing measured for $label (--force to measure anyway)"

    {
        echo "measurement   : $label"
        echo "commit        : $(git -C "$ROOT" log -1 --format='%H %s' "${COMMIT[$label]}")"
        echo "rustc         : ${RUSTC[$label]}"
        echo "features      : ${FEATURES:-all}"
        echo "bench         : $BENCH"
        echo "filter        : ${FILTER:-none}"
        echo "quick         : $QUICK"
        echo "forced        : $FORCE"
        echo "processor     : $(sed -n 's/^model name[^:]*: //p;T;q' /proc/cpuinfo)"
        echo "threads       : $(nproc)"
        echo "kernel        : $(uname -r)"
        echo "rayon threads : ${RAYON_NUM_THREADS:-not set}"
        echo "governor      : $(cpufreq scaling_governor)"
        echo "energy pref.  : $(cpufreq energy_performance_preference)"
        echo "power         : $(power)"
        echo "CPUs busy     : $BUSY % before the start"
        echo "load          : $(cut -d' ' -f1-3 /proc/loadavg)"
        echo "start         : $(date --iso-8601=seconds)"
    } > "$directory/conditions.txt"

    service_times | sort > "$directory/.services"
    start=$SECONDS
    # The status of a stopped run is seen in the number of cases.
    CRITERION_HOME="$directory/criterion" \
        bench_inhibited "$label" 2>&1 | tee "$directory/log.txt" || true
    obtained=$(count_results "$directory/criterion")
    {
        echo "end           : $(date --iso-8601=seconds)"
        echo "power         : $(power) at the end"
        echo "cases         : $obtained measured, $expected expected"
        echo
        echo "CPU time of the services meanwhile, over $((SECONDS - start)) s (0.1 s or more):"
        join "$directory/.services" <(service_times | sort) \
            | awk '{ s = ($3 - $2) / 1e9; if (s >= 0.1) printf "%10.1f s  %s\n", s, $1 }' | sort -rn
    } >> "$directory/conditions.txt"
    rm -f "$directory/.services"
    ((obtained == expected)) || die "$label: $obtained cases measured, $expected expected" 1
    touch "$directory/complete"
}

bench_inhibited() {
    local label=$1
    (
        cd "$(tree_of "$label")"
        export CARGO_TARGET_DIR
        CARGO_TARGET_DIR="$(target_of "$label")"
        with_toolchain "$label" "${INHIBIT[@]}" cargo bench --locked --bench "$BENCH" \
            "${CARGO_FEATURES[@]}" -- "${CRITERION[@]}"
    )
}

for label in "${LABELS[@]}"; do
    measure "$label"
done

[[ -z $NOTE ]] || printf '%s' "$NOTE" > "$RESULTS/differing-sources.txt"
step "Finished"
if command -v zip > /dev/null; then
    cd "$RESULTS"
    rm -f results.zip
    find . -type f \( -path '*/new/benchmark.json' -o -path '*/new/estimates.json' \
        -o -path '*/new/sample.json' -o -name '*.txt' \) | sort | zip -q results.zip -@
    echo "   Results in $RESULTS, archived in results.zip"
else
    echo "   Results in $RESULTS (zip not found, no archive)"
fi
