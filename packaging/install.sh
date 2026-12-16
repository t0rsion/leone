#!/bin/sh
set -eu
prefix=${PREFIX:-"$HOME/.local"}
root=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

target_marker=$root/archive-target
if [ ! -f "$target_marker" ] || [ -L "$target_marker" ]; then
    echo "error: archive target marker is missing" >&2
    exit 1
fi
archive_target=$(cat "$target_marker") || {
    echo "error: archive target marker cannot be read" >&2
    exit 1
}
case "$archive_target" in
    x86_64-unknown-linux-gnu)
        archive_platform=linux-x86_64
        ;;
    aarch64-apple-darwin)
        archive_platform=darwin-arm64
        ;;
    *)
        echo "error: archive target marker is invalid" >&2
        exit 1
        ;;
esac
if ! printf '%s\n' "$archive_target" | cmp -s - "$target_marker"; then
    echo "error: archive target marker is malformed" >&2
    exit 1
fi

host_os=$(uname -s) || {
    echo "error: cannot determine host operating system" >&2
    exit 1
}
host_arch=$(uname -m) || {
    echo "error: cannot determine host architecture" >&2
    exit 1
}
case "$host_os:$host_arch" in
    Linux:x86_64) host_target=x86_64-unknown-linux-gnu ;;
    Darwin:arm64) host_target=aarch64-apple-darwin ;;
    *)
        echo "error: unsupported host $host_os/$host_arch; archives support Linux x86_64 and Darwin arm64" >&2
        exit 1
        ;;
esac
if [ "$archive_target" != "$host_target" ]; then
    echo "error: archive $archive_platform does not match host $host_os/$host_arch" >&2
    exit 1
fi

share="$prefix/share/leone"
install -d "$prefix/bin" "$share/tools"
install -m 0755 "$root/bin/leone" "$prefix/bin/leone"
for file in README.md compatibility.json package-info.json environment.json; do
    [ -f "$root/$file" ] || continue
    install -m 0644 "$root/$file" "$share/$file"
done
for tool in checksum.sh check-branches.py; do
    [ -f "$root/tools/$tool" ] || continue
    install -m 0755 "$root/tools/$tool" "$share/tools/$tool"
done
for file in "$root"/plans/*.json "$root"/docs/*.md; do
    [ -f "$file" ] || continue
    dir=${file%/*}
    install -d "$share/${dir##*/}"
    install -m 0644 "$file" "$share/${dir##*/}/"
done
printf 'installed %s\n' "$prefix/bin/leone"
