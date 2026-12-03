#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the fork's Swift shell and package it with a compatible oMLX runtime."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
MAC = ROOT / 'apps/omlx-mac'


def run(*args, **kwargs):
    return subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--donor', type=Path, required=True,
                        help='oMLX app supplying Python, MLX and compiled assets')
    parser.add_argument('--sdk', type=Path)
    parser.add_argument('--native-app', type=Path, help='Swift app already built by Xcode')
    parser.add_argument('--app-only', action='store_true', help='Skip creating the installer disk image')
    parser.add_argument('--skip-compile', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'dist/meeting-workbench')
    # A stable identity keeps the app's designated requirement unchanged across
    # rebuilds, so macOS privacy permissions (removable volumes, microphone)
    # are granted once instead of after every ad-hoc build. See
    # create_local_signing_identity.sh.
    parser.add_argument('--sign-identity', default=os.environ.get('OMLX_MEETING_SIGN_IDENTITY', '-'),
                        help="codesign identity (SHA-1 or name); '-' signs ad-hoc")
    parser.add_argument('--keychain', type=Path, default=os.environ.get('OMLX_MEETING_SIGN_KEYCHAIN'),
                        help='keychain holding --sign-identity')
    parser.add_argument('--keychain-password-file', type=Path,
                        default=os.environ.get('OMLX_MEETING_SIGN_KEYCHAIN_PASSWORD_FILE'),
                        help='unlock --keychain non-interactively (e.g. over SSH)')
    args = parser.parse_args()
    sign_flags = ['--force', '--sign', args.sign_identity]
    if args.keychain:
        keychain = args.keychain.expanduser()
        if args.keychain_password_file:
            password = args.keychain_password_file.expanduser().read_text().strip()
            run('/usr/bin/security', 'unlock-keychain', '-p', password, keychain)
        sign_flags += ['--keychain', keychain]
    donor = args.donor.expanduser().resolve()
    donor_info = plistlib.loads((donor/'Contents/Info.plist').read_bytes())
    python_layer = Path('Python/framework-mlx-base/lib/python3.11/site-packages')
    donor_packages = donor/'Contents/Resources'/python_layer
    mlx_version = re.search(r'^\s+"mlx==([^"]+)"', (ROOT/'pyproject.toml').read_text(), re.M).group(1)
    if not (donor_packages/f'mlx-{mlx_version}.dist-info').is_dir():
        parser.error(f'The donor must contain MLX {mlx_version} to match the native kernel ABI.')
    version = re.search(r'^__version__\s*=\s*"([^"]+)"', (ROOT/'omlx/_version.py').read_text(), re.M).group(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.native_app:
        native = args.native_app.resolve()/'Contents'
        native_info = plistlib.loads((native/'Info.plist').read_bytes())
        binary = native/'MacOS'/native_info['CFBundleExecutable']
    else:
        if args.sdk is None:
            parser.error('--sdk is required for SwiftPM builds.')
        state = ROOT/'.artifacts/native-build'
        state.mkdir(parents=True, exist_ok=True)
        flags = ['--package-path', str(MAC), '--cache-path', str(state/'cache'),
                 '--config-path', str(state/'config'), '--security-path', str(state/'security'),
                 '--sdk', str(args.sdk), '-c', 'release', '-j', '2']
        if not args.skip_compile:
            print('Compiling the native Swift shell…', flush=True)
            run('/usr/bin/swift', 'build', *flags)
        binpath = Path(subprocess.check_output(['/usr/bin/swift', 'build', *flags, '--show-bin-path'],
                                              text=True).strip())
        binary = binpath/'oMLXMeeting'
    if not binary.is_file():
        parser.error('Native executable is missing; compile before packaging.')
    app = output/'oMLX Meeting Workbench.app'
    dmg = output/f'oMLX-Meeting-Workbench-{version}-arm64.dmg'
    with tempfile.TemporaryDirectory(prefix='stage-', dir=output) as folder:
        stage = Path(folder)
        staged_app = stage/app.name
        print('Copying the compatible Python/MLX runtime and compiled assets…', flush=True)
        run('/usr/bin/ditto', '--noqtn', donor, staged_app)
        contents = staged_app/'Contents'
        resources = contents/'Resources'
        old_executable = contents/'MacOS'/donor_info['CFBundleExecutable']
        old_executable.unlink()
        shutil.copy2(binary, contents/'MacOS/oMLXMeeting')
        info = dict(donor_info)
        info.update(CFBundleIdentifier='io.github.dmytroshkvyra.omlx-meeting',
                    CFBundleExecutable='oMLXMeeting', CFBundleName='oMLX Meeting Workbench',
                    CFBundleDisplayName='oMLX Meeting Workbench',
                    CFBundleShortVersionString=version,
                    OMLXDistributionFlavor='meeting',
                    NSMicrophoneUsageDescription='Record your microphone for meeting transcription and voice input.')
        info['CFBundleURLTypes'] = [{'CFBundleURLName': info['CFBundleIdentifier']+'.url',
                                    'CFBundleURLSchemes': ['omlxmeeting']}]
        (contents/'Info.plist').write_bytes(plistlib.dumps(info))
        if args.native_app:
            run('/usr/bin/ditto', native/'Resources', resources)
        for source, destination in [(ROOT/'omlx', resources/'omlx'),
                (ROOT/'apps/omlx-web/omlx_web', resources/'omlx_web')]:
            # Preserve matching donor native kernels, while replacing Python/UI
            # source. The donor and the source require the same MLX ABI version.
            run('/usr/bin/rsync', '-a', '--delete', '--exclude=__pycache__', '--exclude=*.pyc',
                '--exclude=*.so', '--exclude=*.dylib', '--exclude=*.metallib',
                '--exclude=csrc', '--exclude=include', str(source)+'/', str(destination)+'/')
        kernel_source = ROOT/'omlx/custom_kernels'
        kernel_destination = resources/'omlx/custom_kernels'
        for artifact in sorted(kernel_source.rglob('*')):
            if artifact.suffix not in ('.so', '.metallib'):
                continue
            destination = kernel_destination/artifact.relative_to(kernel_source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(artifact, destination)
            if artifact.suffix == '.so':
                run('/usr/bin/codesign', *sign_flags, destination)
        packages = resources/python_layer
        run(sys.executable, '-m', 'pip', 'install', '--no-deps', '--only-binary=:all:',
            '--target', packages, 'opencv-python-headless>=4.10,<6')
        for library in (packages/'cv2').rglob('*.dylib'):
            run('/usr/bin/codesign', *sign_flags, library)
        for extension in (packages/'cv2').rglob('*.so'):
            run('/usr/bin/codesign', *sign_flags, extension)
        run(sys.executable, resources/'omlx/custom_kernels/bitplane/install.py', '--site-packages', packages)
        if not args.native_app:
            for bundle in binpath.glob('*.bundle'):
                shutil.copytree(bundle, resources/bundle.name, dirs_exist_ok=True)
        for name in ('omlx-cli', 'omlx-cluster-python'):
            wrapper = contents/'MacOS'/name
            if wrapper.exists():
                text = wrapper.read_text()
                # Idempotent: a previous meeting build used as donor already has these.
                if 'OMLX_BASE_PATH' not in text:
                    text = text.replace('set -eu\n', '''set -eu
export OMLX_BASE_PATH="${OMLX_BASE_PATH:-$HOME/.omlx-meeting}"
export OMLX_PORT="${OMLX_PORT:-18081}"
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin"
''', 1)
                wrapper.write_text(text)
                wrapper.chmod(0o755)
                run('/usr/bin/codesign', *sign_flags, wrapper)
        metadata = {'source_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                    'source_dirty': bool(subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True)),
                    'native_shell': 'Xcode' if args.native_app else 'SwiftPM',
                    'runtime_donor': donor.name, 'architecture': 'arm64',
                    'signature': ('local ad-hoc' if args.sign_identity == '-' else
                                  'local self-signed identity') + '; not notarized by Apple'}
        (resources/'meeting-build.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print('Signing and verifying the application…', flush=True)
        run('/usr/bin/codesign', *sign_flags, '--entitlements',
            MAC/'Resources/oMLX.entitlements', staged_app)
        run('/usr/bin/codesign', '--verify', '--deep', '--strict', staged_app)
        if app.exists():
            shutil.rmtree(app)
        staged_app.rename(app)
    if args.app_only:
        print(json.dumps({'app': str(app)}, indent=2), flush=True)
        return
    with tempfile.TemporaryDirectory(prefix='dmg-', dir=output) as folder:
        image_root = Path(folder)
        # The app is copied into the image; the Applications link enables drag-install.
        run('/usr/bin/ditto', '--noqtn', app, image_root/app.name)
        (image_root/'Applications').symlink_to('/Applications')
        print('Creating the disk image…', flush=True)
        run('/usr/bin/hdiutil', 'create', '-ov', '-volname', 'oMLX Meeting Workbench',
            '-srcfolder', image_root, '-format', 'UDZO', dmg)
    print(json.dumps({'app': str(app), 'dmg': str(dmg)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
