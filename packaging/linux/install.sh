#!/bin/bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
prefix=${PREFIX:-"$HOME/.local"}
[[ "$prefix" = /* ]] || prefix="$PWD/$prefix"
cd -- "$root"
for path in bin/tanova-{app,cli}; do
    install -Dm755 -- "$path" "$prefix/$path"
done
for path in share/icons/hicolor/{256x256/apps/tanova.png,scalable/apps/tanova.svg} share/mime/packages/tanova-mime.xml; do
    install -Dm644 -- "$path" "$prefix/$path"
done
# Escape the quoted Exec argument first, then the desktop file string value.
app="$prefix/bin/tanova-app"
launcher=
# GLib checks the executable before expanding percent escapes.
if [[ "$app" == *%* ]]; then launcher='/usr/bin/env -- '; fi
app=${app//%/%%}
app=${app//\\/\\\\}
app=${app//\"/\\\"}
app=${app//\$/\\\$}
app=${app//\`/\\\`}
app=${app//\\/\\\\}
desktop_dir="$prefix/share/applications"
mkdir -p -- "$desktop_dir"
TANOVA_DESKTOP_LAUNCHER="$launcher" TANOVA_DESKTOP_EXEC="$app" awk '
    /^Exec=/ { print "Exec=" ENVIRON["TANOVA_DESKTOP_LAUNCHER"] "\"" ENVIRON["TANOVA_DESKTOP_EXEC"] "\" %F"; next }
    { print }
' share/applications/tanova.desktop > "$desktop_dir/tanova.desktop"
install -Dm755 -- uninstall.sh "$prefix/share/tanova/uninstall.sh"
for doc in LICENSE-MIT LICENSE-APACHE README.md CHANGELOG.md; do
    install -Dm644 -- "$doc" "$prefix/share/tanova/$doc"
done
if command -v update-desktop-database >/dev/null; then update-desktop-database "$prefix/share/applications"; fi
if command -v update-mime-database >/dev/null; then update-mime-database "$prefix/share/mime"; fi
icons_dir="$prefix/share/icons/hicolor"
if command -v gtk-update-icon-cache >/dev/null && ! gtk-update-icon-cache -f -t "$icons_dir"; then
    printf 'Could not refresh icon cache: %s\n' "$icons_dir" >&2
fi
