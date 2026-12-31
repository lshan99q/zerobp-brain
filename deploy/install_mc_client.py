"""Download and assemble a standalone Fabric 1.21.1 Minecraft client in deploy/mc-client/."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MOJANG_MANIFEST = 'https://piston-meta.mojang.com/mc/game/version_manifest_v2.json'
FABRIC_PROFILE_TMPL = 'https://meta.fabricmc.net/v2/versions/loader/{mc}/{loader}/profile/json'
USER_AGENT = 'zerobp-brain-wp2/1.0'


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode('utf-8'))


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open('wb') as f:
        while True:
            chunk = resp.read(131072)
            if not chunk:
                break
            f.write(chunk)
    os.replace(tmp, dest)


def rules_allow_linux(rules: Optional[List[dict]]) -> bool:
    if not rules:
        return True
    allowed = False
    for rule in rules:
        action = rule.get('action', 'allow')
        os_info = rule.get('os')
        match = True
        if os_info:
            name = os_info.get('name')
            arch = os_info.get('arch')
            if name and name != 'linux':
                match = False
            if arch and arch not in ('x64', 'x86_64', 'amd64'):
                match = False
        if match:
            allowed = (action == 'allow')
    return allowed


def maven_to_path(coord: str) -> str:
    parts = coord.split(':')
    group = parts[0].replace('.', '/')
    artifact = parts[1]
    version = parts[2]
    classifier = f'-{parts[3]}' if len(parts) > 3 else ''
    return f'{group}/{artifact}/{version}/{artifact}-{version}{classifier}.jar'


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mc-version', default='1.21.1')
    ap.add_argument('--fabric-loader', default='0.16.10')
    ap.add_argument('--dir', default='deploy/mc-client')
    args = ap.parse_args()

    root = Path(args.dir).resolve()
    lib_dir = root / 'libraries'
    natives_dir = root / 'natives'
    assets_dir = root / 'assets'
    (root / 'mods').mkdir(parents=True, exist_ok=True)
    (root / 'config').mkdir(parents=True, exist_ok=True)
    natives_dir.mkdir(parents=True, exist_ok=True)

    print(f'[mc-client] Fetching Mojang manifest for {args.mc_version}...')
    manifest = fetch_json(MOJANG_MANIFEST)
    ver_entry = next((v for v in manifest['versions'] if v['id'] == args.mc_version), None)
    if ver_entry is None:
        raise RuntimeError(f'MC version {args.mc_version} not found')
    vanilla = fetch_json(ver_entry['url'])
    fabric = fetch_json(FABRIC_PROFILE_TMPL.format(mc=args.mc_version, loader=args.fabric_loader))

    tasks: List[Tuple[str, Path]] = []
    classpath_entries: List[Path] = []
    seen_coords: Dict[str, int] = {}
    native_jars: List[Path] = []

    # 1) Fabric libraries (override matching group:artifact from vanilla)
    for lib in fabric.get('libraries', []):
        coord = lib['name']
        key = ':'.join(coord.split(':')[:2])
        rel = maven_to_path(coord)
        base_url = lib.get('url', 'https://maven.fabricmc.net/').rstrip('/')
        url = f'{base_url}/{rel}'
        dest = lib_dir / rel
        tasks.append((url, dest))
        seen_coords[key] = len(classpath_entries)
        classpath_entries.append(dest)

    # 2) Vanilla libraries (Linux x64 only)
    for lib in vanilla.get('libraries', []):
        if not rules_allow_linux(lib.get('rules')):
            continue
        coord = lib.get('name', '')
        # Skip non-x64 linux natives (arm64/arm32)
        if 'natives-linux-arm' in coord:
            continue
        key = ':'.join(coord.split(':')[:2])
        downloads = lib.get('downloads', {})
        art = downloads.get('artifact')
        if art and art.get('url') and art.get('path'):
            dest = lib_dir / art['path']
            tasks.append((art['url'], dest))
            if 'natives-linux' in coord:
                native_jars.append(dest)
            if key not in seen_coords or 'natives-' in coord:
                seen_coords[key] = len(classpath_entries)
                classpath_entries.append(dest)
        classifiers = downloads.get('classifiers', {})
        nat = classifiers.get('natives-linux')
        if nat and nat.get('url') and nat.get('path'):
            dest = lib_dir / nat['path']
            tasks.append((nat['url'], dest))
            native_jars.append(dest)

    # 3) Vanilla client jar
    client_jar = root / f'minecraft-{args.mc_version}-client.jar'
    tasks.append((vanilla['downloads']['client']['url'], client_jar))
    classpath_entries.append(client_jar)

    # 4) Asset index JSON (minimal footprint: index file + empty objects dir; textures are inside client.jar)
    asset_index = vanilla['assetIndex']
    asset_index_id = asset_index['id']
    asset_index_file = assets_dir / 'indexes' / f'{asset_index_id}.json'
    (assets_dir / 'objects').mkdir(parents=True, exist_ok=True)
    tasks.append((asset_index['url'], asset_index_file))

    # Deduplicate download tasks
    unique_tasks = list({str(dest): (url, dest) for url, dest in tasks}.values())
    print(f'[mc-client] Downloading {len(unique_tasks)} artifacts...')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_file, url, dest) for url, dest in unique_tasks]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    # Extract Linux x64 .so natives
    for njar in native_jars:
        if not njar.exists():
            continue
        with zipfile.ZipFile(njar, 'r') as zf:
            for member in zf.namelist():
                if member.endswith('.so') and not member.startswith('META-INF/'):
                    out_so = natives_dir / Path(member).name
                    out_so.write_bytes(zf.read(member))

    # Save launch metadata JSON
    dedup_cp: List[str] = []
    seen_cp = set()
    for p in classpath_entries:
        s = str(p)
        if s not in seen_cp:
            seen_cp.add(s)
            dedup_cp.append(s)

    launch_meta = {
        'mc_version': args.mc_version,
        'fabric_loader': args.fabric_loader,
        'main_class': fabric['mainClass'],
        'asset_index': asset_index_id,
        'natives_dir': str(natives_dir),
        'assets_dir': str(assets_dir),
        'classpath': dedup_cp,
    }
    (root / 'launch_meta.json').write_text(json.dumps(launch_meta, indent=2), encoding='utf-8')

    # Write clean headless 720p options.txt if absent
    opts_path = root / 'options.txt'
    if not opts_path.exists():
        opts_path.write_text(
            '\n'.join([
                'version:3955',
                'renderDistance:6',
                'simulationDistance:5',
                'entityDistanceScaling:0.75',
                'graphicsMode:0',
                'ao:false',
                'biomeBlendRadius:0',
                'renderClouds:"false"',
                'entityShadows:false',
                'particles:2',
                'mipmapLevels:0',
                'maxFps:120',
                'enableVsync:false',
                'fullscreen:false',
                'overrideWidth:1280',
                'overrideHeight:720',
                'pauseOnLostFocus:false',
                'narrator:0',
                'tutorialStep:none',
                'onboardAccessibility:false',
                'soundCategory_master:0.0',
                'gamma:0.5',
                'fov:0.0',
            ]) + '\n',
            encoding='utf-8',
        )
    print(f'[mc-client] Ready: mainClass={fabric["mainClass"]}, cp_jars={len(dedup_cp)}, assetIndex={asset_index_id}')


if __name__ == '__main__':
    main()
