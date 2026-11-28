#!/usr/bin/env bash
# Report rows whose time grew beyond the permitted percentage.
set -euo pipefail

if [[ $# != 3 || ! $3 =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    echo "Usage: $0 BEFORE AFTER PERCENT" >&2
    exit 2
fi
if [[ ! -r $1 || ! -r $2 ]]; then
    echo "Both benchmark files must be readable" >&2
    exit 2
fi

awk -v limit="$3" '
/ ns\/op/ {
    name = $0
    sub(/[[:space:]]+[0-9]+([.][0-9]+)?[[:space:]]+ns\/op.*/, "", name)
    for (i = 2; i <= NF; ++i) {
        if ($i != "ns/op")
            continue
        value = $(i - 1) + 0
        if (!reading_after) {
            before[name] = value
            ++baseline_rows
        } else {
            seen[name] = 1
            if (!(name in before)) {
                printf "Missing baseline: %s\n", name
                failed = 1
            } else if (value > before[name] * (1 + limit / 100)) {
                printf "%s %.3f -> %.3f ns/op (+%.2f%%)\n", name, before[name], value, 100 * (value / before[name] - 1)
                failed = 1
            }
        }
        break
    }
}
END {
    if (!baseline_rows) {
        print "No baseline benchmark rows found"
        failed = 1
    }
    for (name in before)
        if (!(name in seen)) {
            printf "Missing comparison row: %s\n", name
            failed = 1
        }
    exit failed
}
' "$1" reading_after=1 "$2"
