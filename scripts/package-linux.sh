#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$root"
skip_build=false
tar_only=false
require_appimage=false
for arg in "$@"; do
    case "$arg" in
        --skip-build) skip_build=true ;;
        --tar-only) tar_only=true ;;
        --require-appimage) require_appimage=true ;;
        *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;;
    esac
done
if "$tar_only" && "$require_appimage"; then
    printf '%s\n' '--tar-only and --require-appimage are mutually exclusive.' >&2
    exit 2
fi
VERSION=${VERSION:-$(sed -n '/^\[workspace.package\]$/,/^\[/s/^version = "\([^"]*\)"$/\1/p' Cargo.toml)}
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+([-+][A-Za-z0-9.+-]+)?$ ]]
[[ "$(uname -m)" = x86_64 ]]
if ! "$skip_build"; then
    cargo build --locked --release -p tanova-app -p tanova-cli
fi
appimagetool=${APPIMAGETOOL:-appimagetool}
if "$require_appimage" && ! command -v -- "$appimagetool" >/dev/null; then
    printf '%s\n' 'appimagetool is required but was not found.' >&2
    exit 1
fi
mkdir -p dist
name="tanova-v${VERSION}-linux-x86_64"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
top="$stage/$name"
for bin in tanova-app tanova-cli; do
    install -Dm755 -- "target/release/$bin" "$top/bin/$bin"
done
install -Dm644 -- packaging/linux/tanova.desktop "$top/share/applications/tanova.desktop"
install -Dm644 -- packaging/linux/tanova-mime.xml "$top/share/mime/packages/tanova-mime.xml"
install -Dm644 -- assets/icons/tanova-256.png "$top/share/icons/hicolor/256x256/apps/tanova.png"
install -Dm644 -- assets/icons/tanova.svg "$top/share/icons/hicolor/scalable/apps/tanova.svg"
install -m755 -- packaging/linux/{tanova,install.sh,uninstall.sh} "$top/"
install -m644 -- LICENSE-MIT LICENSE-APACHE README.md CHANGELOG.md "$top/"
tar -czf "dist/$name.tar.gz" -C "$stage" "$name"
packages=("$name.tar.gz")
if ! "$tar_only"; then
    if command -v -- "$appimagetool" >/dev/null; then
        appdir="$stage/Tanova.AppDir"
        mkdir -p -- "$appdir/usr/share/doc/tanova"
        cp -a -- "$top/bin" "$top/share" "$appdir/usr/"
        cp -- LICENSE-MIT LICENSE-APACHE README.md CHANGELOG.md "$appdir/usr/share/doc/tanova/"
        install -m755 -- packaging/linux/AppRun "$appdir/AppRun"
        install -m644 -- packaging/linux/tanova.desktop "$appdir/tanova.desktop"
        install -m644 -- assets/icons/tanova-256.png "$appdir/tanova.png"
        ln -s tanova.png "$appdir/.DirIcon"
        ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$appimagetool" --no-appstream "$appdir" "$root/dist/$name.AppImage"
        packages+=("$name.AppImage")
    else
        printf '%s\n' 'appimagetool was not found. Built the tar.gz package only.'
    fi
fi
(cd dist && sha256sum -- "${packages[@]}" > SHA256SUMS-linux.txt)
