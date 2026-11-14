#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Create a local, self-signed code-signing identity for the meeting app.
#
# Ad-hoc signatures change with every build, so macOS treats each rebuild as a
# new app and asks again for privacy permissions (removable volumes holding the
# models, microphone). Signing every build with this one certificate keeps the
# designated requirement stable: grant once, keep across rebuilds.
#
# The identity lives in its own keychain, unlocked by a random password stored
# next to the certificate, so builds also work non-interactively over SSH.
# Nothing is trusted system-wide; this is not an Apple Developer ID.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
DIR="${OMLX_MEETING_SIGN_DIR:-$HOME/.config/omlx-meeting-signing}"
KC="${OMLX_MEETING_SIGN_KEYCHAIN:-$HOME/Library/Keychains/omlx-meeting-signing.keychain-db}"
NAME="oMLX Meeting Workbench Local Signing"

if [ -e "$KC" ]; then
    echo "Keychain already exists: $KC" >&2
else
    mkdir -p "$DIR"; chmod 700 "$DIR"; umask 077
    openssl rand -hex 24 > "$DIR/keychain-password"
    p12pass=$(openssl rand -hex 16)
    work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
    cat > "$work/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $NAME
O = Local build
[ext]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
subjectKeyIdentifier = hash
EOF
    openssl req -x509 -newkey rsa:3072 -sha256 -days 3650 -nodes \
        -keyout "$work/key.pem" -out "$DIR/cert.pem" -config "$work/cert.cnf" 2>/dev/null
    openssl pkcs12 -export -legacy -inkey "$work/key.pem" -in "$DIR/cert.pem" -name "$NAME" \
        -out "$work/identity.p12" -passout "pass:$p12pass"
    kcpw=$(cat "$DIR/keychain-password")
    security create-keychain -p "$kcpw" "$KC"
    security set-keychain-settings "$KC"  # no auto-lock timeout
    security unlock-keychain -p "$kcpw" "$KC"
    security import "$work/identity.p12" -k "$KC" -P "$p12pass" -T /usr/bin/codesign >/dev/null
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$kcpw" "$KC" >/dev/null
fi
sha1=$(openssl x509 -in "$DIR/cert.pem" -noout -fingerprint -sha1 | cut -d= -f2 | tr -d :)
cat <<EOF
Identity: $NAME ($sha1)
Build with:
  python3 apps/omlx-mac/Scripts/build_meeting_app.py --donor <app> --sdk <sdk> \\
    --sign-identity $sha1 --keychain "$KC" \\
    --keychain-password-file "$DIR/keychain-password"
EOF
