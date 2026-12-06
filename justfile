set shell := ["bash", "-euo", "pipefail", "-c"]

# List the recipes
default:
    @just --list --unsorted

# Type-check everything, tests included
check:
    cargo check --all-targets

# Run tests
test *args:
    cargo test {{ args }}

# Lint everything
clippy:
    cargo clippy --all-targets -- -D warnings

# Format everything
fmt:
    cargo fmt --all

# Fail if anything is not formatted
fmt-check:
    cargo fmt --all --check

# Pre-commit check
ci: fmt-check clippy test

# Remove build output and packages
clean:
    cargo clean
    rm -rf dist

# Package this machine's build reproducibly into dist/
dist:
    #!/usr/bin/env bash
    set -euo pipefail
    target="$(rustc -vV | sed -n 's/^host: //p')"
    exe={{ if os() == "windows" { ".exe" } else { "" } }}
    archive={{ if os() == "windows" { "zip" } else { "tar.gz" } }}

    native() { if command -v cygpath >/dev/null; then cygpath -w "$1"; else printf '%s' "$1"; fi; }
    here="$(native "$PWD")"
    cargo_home="$(native "${CARGO_HOME:-$HOME/.cargo}")"
    remap="target.$target.rustflags=['--remap-path-prefix=$here=.', '--remap-path-prefix=$cargo_home=/cargo']"
    export "CFLAGS_${target//-/_}=-ffile-prefix-map=$here=. -ffile-prefix-map=$cargo_home=/cargo"
    export SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"

    cargo build --locked --profile dist --config "$remap"

    id="$(cargo pkgid)"
    name="timingator-cli-${id##*[#@]}-{{ os() }}-{{ arch() }}"
    folder="dist/$name"
    rm -rf "$folder"
    mkdir -p "$folder/licenses"
    cp "target/dist/timingator-cli$exe" "$folder/timingator-cli$exe"

    {
        echo "commit $(git rev-parse HEAD)"
        echo "target $target"
        rustc -V
        cargo -V
    } > "$folder/BUILD.txt"

    cp LICENSE NOTICE "$folder/"
    {
        echo "# Third-party crates in this build"
        echo
        echo "| Crate | Version | Licence |"
        echo "|---|---|---|"
        cargo tree --locked -q -e normal --target "$target" --prefix none --format '| {p} | {l} |' \
            | sed -E '/ \((\/|[A-Za-z]:)/d; s/ \((\*|proc-macro)\)//g; s/^\| ([^[:space:]]+) v([^[:space:]]+) /| \1 | \2 /; s/\|  \|$/| see the crate |/' \
            | LC_ALL=C sort -u
    } > "$folder/licenses/THIRD-PARTY.md"

    cd dist
    if [[ {{ os() }} == windows ]]; then
        rm -f "$name.zip"
        7z a -tzip -mx=9 -mtm=off -mtc=off -mta=off -mcu=on "$name.zip" "$name" >/dev/null
    else
        tar_bin=tar
        if command -v gtar >/dev/null; then
            tar_bin=gtar
        fi
        if "$tar_bin" --version 2>/dev/null | grep -q 'GNU tar'; then
            "$tar_bin" --sort=name --mtime="@$SOURCE_DATE_EPOCH" --owner=0 --group=0 --numeric-owner \
                --mode=a=rX,u+w --format=gnu -c "$name" | gzip -9n > "$name.tar.gz"
        else
            COPYFILE_DISABLE=1 "$tar_bin" -cf - "$name" | gzip -9n > "$name.tar.gz"
        fi
    fi
    cd ..
    echo "dist/$name.$archive"
