#!/bin/bash
set -euo pipefail
prefix=${PREFIX:-"$HOME/.local"}
rm -f -- "$prefix"/bin/tanova-{app,cli} \
    "$prefix/share/applications/tanova.desktop" \
    "$prefix"/share/icons/hicolor/{256x256/apps/tanova.png,scalable/apps/tanova.svg} \
    "$prefix/share/mime/packages/tanova-mime.xml" \
    "$prefix"/share/tanova/{uninstall.sh,LICENSE-MIT,LICENSE-APACHE,README.md,CHANGELOG.md}
if [[ -d "$prefix/share/applications" ]] && command -v update-desktop-database >/dev/null; then update-desktop-database "$prefix/share/applications"; fi
if [[ -d "$prefix/share/mime" ]] && command -v update-mime-database >/dev/null; then update-mime-database "$prefix/share/mime"; fi
