#!/usr/bin/env bash
set -euo pipefail

root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$root"

# Library and binary functions fail above maximum; watch_minimum through maximum is watch-listed.
# Tests and examples are exempt.
maximum=15
watch_minimum=11
baseline_root=${LEONE_COMPLEXITY_BASELINE:-}
metrics=$(mktemp)
functions=$(mktemp)
sorted_functions=$(mktemp)
test_scope=$(mktemp)
tracked=$(mktemp)
metrics_files=()
trap 'rm -f "$metrics" "$functions" "$sorted_functions" "$test_scope" "$tracked" "${metrics_files[@]}"' EXIT HUP INT TERM

if ! command -v rust-code-analysis-cli >/dev/null 2>&1; then
  echo "rust-code-analysis-cli 0.0.25 is required" >&2
  exit 2
fi
if [[ "$(rust-code-analysis-cli --version 2>/dev/null)" != "rust-code-analysis-cli 0.0.25" ]]; then
  echo "rust-code-analysis-cli 0.0.25 is required" >&2
  exit 2
fi
if ! command -v jq >/dev/null 2>&1; then
  echo "jq is required" >&2
  exit 2
fi
if ! git ls-files --cached --others --exclude-standard -z >"$tracked"; then
  echo "git source inventory failed" >&2
  exit 2
fi
if [[ -n "$baseline_root" && ! -d "$baseline_root" ]]; then
  echo "complexity baseline does not exist: $baseline_root" >&2
  exit 2
fi

rust_files=()
python_files=()
c_files=()
cpp_files=()
cuda_files=()
metal_files=()
swift_files=()
shell_files=()
source_files=()
listed_count=0
excluded_external_count=0
while IFS= read -r -d '' file; do
  [[ -f "$file" ]] || continue
  listed_count=$((listed_count + 1))
  case "$file" in
    external/llama.cpp/*)
      excluded_external_count=$((excluded_external_count + 1))
      continue
      ;;
    *.rs) rust_files+=("$file"); source_files+=("$file") ;;
    *.py) python_files+=("$file"); source_files+=("$file") ;;
    *.c|*.h) c_files+=("$file"); source_files+=("$file") ;;
    *.cc|*.cpp|*.cxx|*.hh|*.hpp|*.hxx|*.inc|*.m|*.mm)
      cpp_files+=("$file")
      source_files+=("$file")
      ;;
    *.cu|*.cuh) cuda_files+=("$file"); source_files+=("$file") ;;
    *.swift) swift_files+=("$file"); source_files+=("$file") ;;
    *.metal) metal_files+=("$file"); source_files+=("$file") ;;
    *.sh) shell_files+=("$file"); ;;
  esac
done <"$tracked"

analyze_group() {
  local category=$1
  local language=$2
  shift 2
  local raw expected actual args
  if (( $# == 0 )); then
    return 0
  fi

  raw=$(mktemp)
  expected=$(mktemp)
  actual=$(mktemp)
  metrics_files+=("$raw" "$expected" "$actual")
  args=(--language-type "$language" -m -O json --pr)
  for file in "$@"; do
    args+=(-p "$file")
  done
  if ! rust-code-analysis-cli "${args[@]}" >"$raw"; then
    echo "rust-code-analysis-cli failed for $category sources" >&2
    return 1
  fi
  if ! jq -e -s \
    'all(.[]; (.name | type) == "string" and (.metrics.loc.sloc | type) == "number")' \
    "$raw" >/dev/null; then
    echo "rust-code-analysis-cli returned incomplete metrics for $category sources" >&2
    return 1
  fi
  if ! jq -e -s \
    'all(.[] | .. | objects | select(.kind? == "function");
      (.metrics.cyclomatic.sum | type) == "number")' \
    "$raw" >/dev/null; then
    echo "rust-code-analysis-cli returned incomplete function metrics for $category sources" >&2
    return 1
  fi
  if [[ "$category" == metal ]] && ! jq -e -s \
    'all(.[]; ([.. | objects | select(.kind? == "function")] | length) > 0)' \
    "$raw" >/dev/null; then
    echo "rust-code-analysis-cli found no Metal functions" >&2
    return 1
  fi

  printf '%s\n' "$@" | LC_ALL=C sort -u >"$expected"
  jq -r '.name' "$raw" | LC_ALL=C sort -u >"$actual"
  if ! cmp -s "$expected" "$actual"; then
    echo "rust-code-analysis-cli did not parse every tracked $category source" >&2
    comm -23 "$expected" "$actual" | sed 's/^/  missing: /' >&2
    comm -13 "$expected" "$actual" | sed 's/^/  unexpected: /' >&2
    return 1
  fi

  jq -r --arg category "$category" '
    [$category, .name, .metrics.loc.sloc,
      ([.. | objects | select(.kind? == "function")] | length)] | @tsv
  ' "$raw" >>"$metrics"
  jq -r --arg category "$category" '
    .name as $file
    | ..
    | objects
    | select(.kind? == "function")
    | [$file, (.start_line // 0), (.name // "<anonymous>"),
      .metrics.cyclomatic.sum, $category]
    | @tsv
  ' "$raw" >>"$functions"
}

analyze_group rust rust "${rust_files[@]}"
analyze_group python python "${python_files[@]}"
analyze_group c cpp "${c_files[@]}"
analyze_group cpp cpp "${cpp_files[@]}"
analyze_group cuda cpp "${cuda_files[@]}"
# Metal Shading Language uses the C++ parser because rust-code-analysis has no MSL grammar.
analyze_group metal cpp "${metal_files[@]}"
swift_syntax_status=not_present
if (( ${#swift_files[@]} > 0 )); then
  platform=$(uname -s)
  require_syntax=${LEONE_REQUIRE_SWIFT_SYNTAX:-0}
  if [[ -z "${LEONE_SWIFTLINT_BIN:-}" && "$platform" != Darwin && "$require_syntax" != 1 ]] &&
    ! command -v swiftlint >/dev/null 2>&1; then
    swift_syntax_status=skipped
    echo "swift coverage=skipped files=${#swift_files[@]} reason=SwiftLint not found; set LEONE_SWIFTLINT_BIN to check Swift"
  elif [[ "$platform" != Darwin && "$require_syntax" != 1 ]] &&
    ! command -v swiftc >/dev/null 2>&1; then
    swift_syntax_status=unvalidated
    LEONE_ALLOW_UNVALIDATED_SWIFT_SYNTAX=1 \
      scripts/check-swift-complexity.sh "${swift_files[@]}"
  else
    swift_syntax_status=validated
    scripts/check-swift-complexity.sh "${swift_files[@]}"
  fi
fi

# rust-code-analysis reports no module spaces, so Rust test modules are found from source.
# A test module is declared under #[cfg(test)] or #[cfg(all(test, ...))], or by a test module. An inline test module ends at the closing brace rustfmt aligns with it.
module_graph=$(mktemp)
metrics_files+=("$module_graph")
if (( ${#rust_files[@]} > 0 )); then
  awk '
    function parent(path) {
      if (path !~ /\//) return ""
      sub(/\/[^\/]*$/, "", path)
      return path "/"
    }
    function normalize(path,    parts, kept, count, depth, i, result) {
      count = split(path, parts, "/")
      depth = 0
      for (i = 1; i <= count; i++) {
        if (parts[i] == "" || parts[i] == ".") continue
        if (parts[i] == ".." && depth > 0) { depth--; continue }
        kept[++depth] = parts[i]
      }
      result = ""
      for (i = 1; i <= depth; i++) result = result (i > 1 ? "/" : "") kept[i]
      return result
    }
    function declare(child) {
      print (pending ? "test_module" : "module") "\t" FILENAME "\t" child
    }
    FNR == 1 { pending = 0; path_attribute = ""; in_block = 0 }
    in_block {
      if ($0 == block_end) {
        print "range\t" FILENAME "\t" block_start "\t" FNR
        in_block = 0
      }
      next
    }
    /^[ \t]*#\[cfg\((test|all\(test, .*\))\)\][ \t]*$/ { pending = 1; next }
    /^[ \t]*#\[path = "[^"]*"\][ \t]*$/ {
      path_attribute = $0
      sub(/^[ \t]*#\[path = "/, "", path_attribute)
      sub(/"\][ \t]*$/, "", path_attribute)
      next
    }
    /^[ \t]*(#\[|\/\/)/ { next }
    pending && /^[ \t]*(pub(\([a-z:]+\))? )?mod [A-Za-z0-9_]+ \{[ \t]*$/ {
      block_end = $0
      sub(/[^ \t].*$/, "", block_end)
      block_end = block_end "}"
      block_start = FNR
      in_block = 1
      pending = 0
      path_attribute = ""
      next
    }
    /^[ \t]*(pub(\([a-z:]+\))? )?mod [A-Za-z0-9_]+;[ \t]*$/ {
      name = $0
      sub(/^[ \t]*(pub(\([a-z:]+\))? )?mod /, "", name)
      sub(/;.*$/, "", name)
      if (path_attribute != "") {
        declare(normalize(parent(FILENAME) path_attribute))
      } else {
        base = parent(FILENAME)
        if (FILENAME !~ /(^|\/)(mod|lib|main)\.rs$/) {
          stem = FILENAME
          sub(/^.*\//, "", stem)
          sub(/\.rs$/, "", stem)
          base = base stem "/"
        }
        declare(base name ".rs")
        declare(base name "/mod.rs")
      }
      pending = 0
      path_attribute = ""
      next
    }
    { pending = 0; path_attribute = "" }
  ' "${rust_files[@]}" >"$module_graph"
fi
# A file reached from a crate root without a test declaration is library code, even when a test
# module elsewhere also includes it by #[path].
awk -F '\t' -v OFS='\t' '
  function reach(set, include_test_edges,    changed, i) {
    do {
      changed = 0
      for (i = 1; i <= edges; i++) {
        if ((parents[i] in set) && !(children[i] in set) &&
          (include_test_edges || !test_edge[i])) {
          set[children[i]] = 1
          changed = 1
        }
      }
    } while (changed)
  }
  FILENAME == ARGV[1] { tracked[$0] = 1; next }
  $1 == "range" { print; next }
  {
    edges++
    parents[edges] = $2
    children[edges] = $3
    test_edge[edges] = ($1 == "test_module")
    declared[$3] = 1
    if (test_edge[edges]) test_files[$3] = 1
  }
  END {
    for (file in tracked) if (!(file in declared)) library[file] = 1
    reach(library, 0)
    reach(test_files, 1)
    for (file in test_files) if ((file in tracked) && !(file in library)) print "file", file
  }
' <(printf '%s\n' "${rust_files[@]}") "$module_graph" >"$test_scope"

# Appends a sixth column: test (exempt) or code (checked).
classified=$(mktemp)
metrics_files+=("$classified")
awk -F '\t' -v OFS='\t' '
  function is_test(file, line, category,    prefix, spans, bounds, count, i) {
    if (match(file, /(^|\/)(tests|examples|benches)\//)) {
      prefix = substr(file, 1, RSTART)
      if (prefix !~ /(^|\/)src\//) return 1
    }
    if (category == "python" && file ~ /(^|\/)(test_[^\/]*|[^\/]*_test)\.py$/) return 1
    if (category != "rust") return 0
    if (file in test_files) return 1
    count = split(test_ranges[file], spans, " ")
    for (i = 1; i <= count; i++) {
      split(spans[i], bounds, ":")
      if (line + 0 >= bounds[1] + 0 && line + 0 <= bounds[2] + 0) return 1
    }
    return 0
  }
  FILENAME == ARGV[1] {
    if ($1 == "range") test_ranges[$2] = test_ranges[$2] " " $3 ":" $4
    else if ($1 == "file") test_files[$2] = 1
    next
  }
  { print $0, (is_test($1, $2, $5) ? "test" : "code") }
' "$test_scope" "$functions" >"$classified"

LC_ALL=C sort -t $'\t' -k4,4nr -k1,1 -k2,2n "$classified" >"$sorted_functions"

for category in rust python c cpp cuda metal; do
  awk -F '\t' -v category="$category" '
    $1 == category {
      files++
      sloc += $3
      functions += $4
    }
    END {
      printf "source category=%s files=%d functions=%d sloc=%.0f\n",
        category, files + 0, functions + 0, sloc + 0
    }
  ' "$metrics"
done

awk -F '\t' -v maximum="$maximum" -v watch_minimum="$watch_minimum" '
  {
    total++
    if ($6 == "test") exempt++
    else if ($4 < watch_minimum) low++
    else if ($4 <= maximum) watch++
    else split_count++
  }
  END {
    printf "functions=%d tests_exempt=%d low_1_%d=%d watch_%d_%d=%d split_%d_plus=%d\n",
      total, exempt, watch_minimum - 1, low, watch_minimum, maximum, watch, maximum + 1, split_count
  }
' "$sorted_functions"
awk -F '\t' '
  $1 == "range" { inline_modules++ }
  $1 == "file" { module_files++ }
  END {
    printf "test scope=tests,examples,benches outside src; python test_*.py; rust cfg(test) inline_modules=%d module_files=%d\n",
      inline_modules + 0, module_files + 0
  }
' "$test_scope"

echo "shell coverage=manual listed_files=${#shell_files[@]} parser=unavailable"
echo "coverage=parsed rust,python,c,cpp,cuda,metal(cpp),swift(SwiftLint); swift_syntax=$swift_syntax_status; external/llama.cpp excluded; shell manual"
other_count=$((listed_count - ${#source_files[@]} - ${#shell_files[@]} - excluded_external_count))
echo "coverage counts: listed=$listed_count parsed=${#source_files[@]} shell=${#shell_files[@]} other=$other_count excluded_external=$excluded_external_count"

if [[ -n "$baseline_root" ]]; then
  baseline_source_files=()
  while IFS= read -r -d '' file; do
    relative=${file#"$baseline_root"/}
    case "$relative" in
      external/llama.cpp/*) continue ;;
      *.rs|*.py|*.c|*.h|*.cc|*.cpp|*.cxx|*.cu|*.cuh|*.hh|*.hpp|*.hxx|*.inc|*.m|*.mm|*.metal|*.swift|*.sh)
        baseline_source_files+=("$file")
        ;;
    esac
  done < <(find "$baseline_root" -type f -print0)
  line_files=("${source_files[@]}" "${shell_files[@]}")
  current_lines=0
  baseline_lines=0
  baseline_files=0
  for file in "${line_files[@]}"; do
    current_lines=$((current_lines + $(wc -l <"$file")))
  done
  for file in "${baseline_source_files[@]}"; do
    baseline_lines=$((baseline_lines + $(wc -l <"$file")))
    baseline_files=$((baseline_files + 1))
  done
  echo "source lines: current=$current_lines baseline=$baseline_lines delta=$((current_lines - baseline_lines)) current_files=${#line_files[@]} baseline_files=$baseline_files"
fi

watch_listed=$(awk -F '\t' -v maximum="$maximum" -v watch_minimum="$watch_minimum" \
  '$6 == "code" && $4 >= watch_minimum && $4 <= maximum { count++ } END { print count + 0 }' "$sorted_functions")
if [[ $watch_listed -ne 0 ]]; then
  echo "watch-listed: complexity $watch_minimum through $maximum in $watch_listed functions; refactor when changed:"
  awk -F '\t' -v maximum="$maximum" -v watch_minimum="$watch_minimum" \
    '$6 == "code" && $4 >= watch_minimum && $4 <= maximum { printf "%5.0f  %s:%s  %s [%s]\n", $4, $1, $2, $3, $5 }' \
    "$sorted_functions"
fi

violations=$(awk -F '\t' -v maximum="$maximum" '$6 == "code" && $4 > maximum { count++ } END { print count + 0 }' "$sorted_functions")
if [[ $violations -ne 0 ]]; then
  echo "cyclomatic complexity exceeds $maximum in $violations functions:" >&2
  awk -F '\t' -v maximum="$maximum" \
    '$6 == "code" && $4 > maximum { printf "%5.0f  %s:%s  %s [%s]\n", $4, $1, $2, $3, $5 }' \
    "$sorted_functions" >&2
  exit 1
fi

case "$swift_syntax_status" in
  unvalidated)
    echo "cyclomatic complexity checks passed (maximum=$maximum; Swift syntax unvalidated; native build required)"
    ;;
  skipped)
    echo "cyclomatic complexity checks passed (maximum=$maximum; Swift skipped: SwiftLint not found)"
    ;;
  *)
    echo "cyclomatic complexity gate passed (maximum=$maximum)"
    ;;
esac
