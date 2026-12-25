#!/usr/bin/env python3
"""Prepare a new, private Linux x86-64 runtime. Rendering itself is offline.

Online setup needs Node.js with built-in Brotli support and about 450 MiB free.
Existing runtime files can be reused with --offline. Only supply trusted system
Vulkan manifests. The optional VROOOM files must match the tested release.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import urllib.request


SCENE = 'Living-Chess-HD.html'
SCENE_URL = ('https://raw.githubusercontent.com/sakrett001-ai/Lazy-crazy-chess/'
             'ca37a4f278739137a6a6cc947ed6057eeaadfc52/game/' + SCENE)
SCENE_SHA = '2e0187add42195791da7819ba7e3aaabfaa7c6482438dc27070802dc831be18e'
PACKAGE = 'https://registry.npmjs.org/@sparticuz/chromium/-/chromium-158.0.1.tgz'
PACKAGE_SHA512 = ('0e47bee3d11584765316268d57ae55efe53458240cbd0a757034acd78cf2e654'
                  '8fbb9850824bf4675dcbf493827d328c18898712137d47f0653ae80b13e1b957')
BROWSER = {
    'chromium': '78af8b346e62fd075f14f898754c867a217302095cac0efb5560f9307aff3121',
    'libEGL.so': 'fed4962486068be22085ba13f7e43473e25967f3499973dac2593993342ebe4b',
    'libGLESv2.so': '05bb5e46459d4949ddbf3f8bd0f12518c40ae1a648da2d131a3dfc9f6fc99d19',
    'libvk_swiftshader.so': 'a68cb7cfcd37c7afe5276885b0b70c90503f8c557b1f72143976e739538e4c82',
    'libvulkan.so.1': '7d36e711f0ffa6101e965e86461bbc4368399f2c541e21c62a673140e9338079',
    'vk_swiftshader_icd.json': 'c9eef28b6b984fec220ef0abfecc40b502d46946706e47bfe97707027cb818bd'
}
VROOOM = {
    'libvulkan_vrooom.so': '7315e90b8ebe4ffa88bd75f40df3508382de2a61b66f1b1c0363ca7ef9e1f346',
    'vrooom_icd.json': '699c138e9ae233a1d789e2eda98c22eee6627b246e187683b6bb04a77c628f4c'
}


def verify(path, digest, algorithm='sha256'):
    check = hashlib.new(algorithm)
    with path.open('rb') as src:
        while block := src.read(1024 * 1024):
            check.update(block)
    if check.hexdigest() != digest:
        raise ValueError(f'Checksum mismatch for {path.name}')


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.startswith('https://'):
            raise ValueError('Refusing a non-HTTPS redirect')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, path, limit):
    with urllib.request.build_opener(HTTPSOnly()).open(url, timeout=90) as src, path.open('xb') as out:
        while data := src.read(1024 * 1024):
            limit -= len(data)
            if limit < 0:
                raise ValueError(f'Oversized download for {path.name}')
            out.write(data)


def unpack(archive, prefix, dest, filenames):
    # Use hardcoded destinations, never paths, links or permissions from an archive.
    allowed = {prefix + name: dest / name for name in filenames}
    with tarfile.open(archive, 'r|*') as tar:
        for member in tar:
            target = allowed.get(member.name)
            if target is None:
                continue
            if not member.isfile() or not 0 < member.size <= 80_000_000:
                raise ValueError(f'Invalid member {member.name}')
            with tar.extractfile(member) as src, target.open('xb') as out:
                shutil.copyfileobj(src, out)
    if not all(p.is_file() for p in allowed.values()):
        raise ValueError(f'Incomplete archive {archive.name}')


def browser_files(work, browser):
    archive = work / 'chromium.tgz'
    download(PACKAGE, archive, 80_000_000)
    verify(archive, PACKAGE_SHA512, 'sha512')
    unpack(archive, 'package/bin/', work, ['chromium.br', 'swiftshader.tar.br'])
    # Node only runs this local stream filter. No package scripts or npm install.
    script = """require('node:stream/promises').pipeline(
        process.stdin, require('node:zlib').createBrotliDecompress(), process.stdout
    ).catch(e => { console.error(e.message); process.exitCode = 1 })"""
    for output in (browser / 'chromium', work / 'swiftshader.tar'):
        with (work / (output.name + '.br')).open('rb') as src, output.open('xb') as out:
            subprocess.run(['node', '-e', script], stdin=src, stdout=out, check=True)
    unpack(work / 'swiftshader.tar', '', browser, set(BROWSER) - {'chromium'})


def system_lavapipe():
    for root in ('/etc', '/usr/local/share', '/usr/share'):
        for name in ('lvp_icd.x86_64.json', 'lvp_icd.json', 'lvp.json'):
            src = Path(root) / 'vulkan/icd.d' / name
            if src.is_file():
                return src
    return None


def install_lavapipe(src, dest):
    src = src.resolve(strict=True)
    info = json.loads(src.read_text(encoding='utf-8'))
    icd = info.get('ICD') if isinstance(info, dict) else None
    name = icd.get('library_path') if isinstance(icd, dict) else None
    if not isinstance(name, str) or not name or icd.get('library_arch', '64') != '64':
        raise ValueError('Expected a 64-bit Vulkan ICD manifest')
    # Relative paths depend on the original manifest location. A bare soname
    # is resolved by the loader against the system library search path.
    if '/' in name:
        library = (src.parent / name).resolve(strict=True)
        if not library.is_file():
            raise ValueError(f'Expected a driver file at {library}')
        icd['library_path'] = str(library)
    dest.write_text(json.dumps(info, indent=2), encoding='utf-8')


def setup(target, lavapipe=None, vrooom=None, offline=None):
    if sys.platform != 'linux' or platform.machine() not in ('x86_64', 'amd64'):
        raise ValueError('This Chromium bundle requires Linux x86-64')
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise ValueError(f'Choose a new or empty runtime directory, found {target}')
    discover = lavapipe is None
    lavapipe = lavapipe or system_lavapipe()
    with TemporaryDirectory(dir=target.parent) as temp:
        work = Path(temp)
        root = work / 'runtime'
        root.mkdir(mode=0o700)
        (root / 'mesa/runtime').mkdir(mode=0o700, parents=True)
        if lavapipe:
            try:
                install_lavapipe(lavapipe, root / 'mesa/lvp.json')
            except (OSError, ValueError) as exc:
                if not discover:
                    raise
                print(f'Skipping unavailable system Lavapipe ({exc})', file=sys.stderr)
                lavapipe = None
        if vrooom:
            dst = root / 'vrooom'
            dst.mkdir()
            if vrooom.is_dir():
                for name in VROOOM:
                    shutil.copyfile(vrooom / name, dst / name)
            else:
                unpack(vrooom, 'VROOOM-linux-x86_64/', dst, VROOOM)
            for name, digest in VROOOM.items():
                verify(dst / name, digest)
            (dst / 'vrooom_icd.json').rename(dst / 'icd.json')
        scene = root / 'scene' / SCENE
        scene.parent.mkdir()
        if offline:
            shutil.copyfile(offline / 'scene' / SCENE, scene)
        else:
            download(SCENE_URL, scene, 6_000_000)
        verify(scene, SCENE_SHA)
        browser = root / 'browser'
        browser.mkdir()
        if not offline:
            browser_files(work, browser)
        for name, digest in BROWSER.items():
            if offline:
                shutil.copyfile(offline / 'browser' / name, browser / name)
            verify(browser / name, digest)
        (browser / 'chromium').chmod(0o700)
        (browser / 'SwiftShader.ini').write_text('[Processor]\nThreadCount=8\n', encoding='ascii')
        root.rename(target)
    return ['swiftshader'] + (['lavapipe'] if lavapipe else []) + (['vrooom'] if vrooom else [])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('target', type=Path, help='New or empty runtime directory')
    cli.add_argument('--lavapipe', type=Path, help='Trusted lvp ICD manifest (default: system lookup)')
    cli.add_argument('--vrooom', type=Path, help='VROOOM-Linux-x86_64.tar.gz or extracted directory')
    cli.add_argument('--offline', type=Path, help='Read pinned scene/ and browser/ from an existing runtime')
    args = cli.parse_args()
    try:
        drivers = setup(args.target, args.lavapipe, args.vrooom, args.offline)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    print(f'{args.target} ready with ' + ', '.join(drivers))


if __name__ == '__main__':
    main()
