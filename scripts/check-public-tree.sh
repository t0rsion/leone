#!/usr/bin/env bash
# Rejects personal paths, email addresses, secrets, and local-only files in the
# tracked tree. Binary files are scanned as bytes. Exit status 1 lists each hit.
set -euo pipefail

cd "$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)"

# The patterns are split so that this file does not match itself.
home='/ho''me/'
users='/Us''ers/'
personal_path="($home|$users)[^/[:space:]\"<>]+|[A-Za-z]:\\\\Us""ers\\\\[^\\\\[:space:]\"<>]+"
email='[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'
secret='BEGIN [A-Z ]*PRIVATE ''KEY|AK''IA[0-9A-Z]{16}|AI''za[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9_]{20,}|s''k-[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}'
agent_record='Sub''agent id|Grok Build'' TUI|Pro''duced by.*Grok'

# RFC 2606 and RFC 6761 reserve these names, so they never identify a person.
reserved="(($home|$users|Us""ers\\\\)example|@(([A-Za-z0-9-]+\.)*example\.(com|net|org)|.*\.(example|invalid)))\$"
# The CORE-MATH MIT license requires its copyright notice in every copy.
vendored='^crates/(leone-cuda/cuda/sampler\.cuh|leone/src/sampler/cr_exp\.rs):[0-9]+:sibid@uvic\.ca$'

status=0

report() {
    printf '%s:\n%s\n' "$1" "$2" >&2
    status=1
}

scan() {
    local hits
    hits=$(git grep -a -n -o -P -e "$2" -- . | grep -vE -e "$reserved" -e "$vendored" || true)
    if [[ -n $hits ]]; then
        report "$1" "$hits"
    fi
}

local_only=$(git ls-files | grep -iE '(^|/)(agents|claude|plan)\.md$|(^|/)\.claude/|\.(gguf|f16|pem|key)$' || true)
if [[ -n $local_only ]]; then
    report "local-only or model files are tracked" "$local_only"
fi
scan "absolute personal paths" "$personal_path"
scan "email addresses" "$email"
scan "private keys or credential tokens" "$secret"
scan "internal agent records" "$agent_record"
exit "$status"
