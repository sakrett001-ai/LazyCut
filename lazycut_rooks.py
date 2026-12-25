"""Offline, pinned game adapter. One Chromium process, one scene, one ICD per worker."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import time

SOURCE_SHA = "2e0187add42195791da7819ba7e3aaabfaa7c6482438dc27070802dc831be18e"
TICKS_SHA = "5d85556b281585cb263f1f7d500dd270ee2219fd2cd4ca1856ac4ce707531162"
DRIVERS = {
    "swiftshader": ("browser/vk_swiftshader_icd.json", "swiftshader"),
    "lavapipe": ("mesa/lvp.json", "llvmpipe"),
    "vrooom": ("vrooom/icd.json", "vrooom"),
}
PROBES = (0, 55, 114, 175, 228)
CLOCK = time.perf_counter


def verified(path, checksum):
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected scene version or damaged file: {path.name}")
    return data


def prepare(runtime, work, width, threads):
    """Private browser settings per export. Do not modify the runtime or source."""
    data = verified(runtime / 'scene/Living-Chess-HD.html', SOURCE_SHA)
    ticks = json.loads(verified(Path(__file__).parent / 'assets/rooks-ticks.json', TICKS_SHA))
    if width == 1920:
        # 2050000 is slightly below the pixel count of a 1920x1080 buffer.
        src = b'Math.sqrt(205e4/('
        if data.count(src) != 1:
            raise ValueError("Unknown scene pixel cap")
        data = data.replace(src, b'Math.sqrt(2073600/(')
    (work / 'scene.html').write_bytes(data)
    (work / 'xdg').mkdir(mode=0o700)
    local = work / 'browser'
    local.mkdir()
    for name in ('chromium', 'libEGL.so', 'libGLESv2.so', 'libvulkan.so.1', 'libvk_swiftshader.so'):
        path = runtime / 'browser' / name
        if path.is_file():
            shutil.copy2(path, local / name)
    if not (local / 'chromium').is_file():
        raise ValueError("Missing Chromium. Run setup_rooks.py first")
    (local / 'SwiftShader.ini').write_text(f'[Processor]\nThreadCount={threads}\n')
    return ticks


def environment(runtime, work, driver, threads):
    path = runtime / DRIVERS[driver][0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {DRIVERS[driver][0]}")
    return {**os.environ, "XDG_RUNTIME_DIR": str(work / 'xdg'), "VK_DRIVER_FILES": str(path),
            "VK_ICD_FILENAMES": str(path), "LP_NUM_THREADS": str(threads),
            "VROOOM_THREADS": str(threads), "VROOOM_WAVE_WIDTH": "64"}


def check_renderer(info, driver, width, height):
    name = info.get("renderer", "").lower()
    if DRIVERS[driver][1] not in name or 'vulkan' not in name:
        raise ValueError(f"Unexpected WebGL renderer for {driver}: {name}")
    if info["size"] != [width, height] or info["samples"] != 4:
        raise ValueError(f"Unexpected canvas size or MSAA: {info}")


def open_scene(browser, work, driver, width, height, errors):
    page = browser.new_page(viewport=dict(width=width, height=height), offline=True,
                            device_scale_factor=1)
    page.on('pageerror', lambda e: errors.append(str(e)[:300]))
    page.on('console', lambda c: errors.append(c.text[:300]) if c.type == "error" else None)
    page.goto((work / 'scene.html').as_uri(), timeout=90000)
    page.add_style_tag(content='#world > :not(#back,#stage,#rigLayer){display:none!important}')
    page.evaluate("""() => {
      document.querySelector('[data-tab=duels]').click();
      document.querySelector('#brawl').click();
      if(chessView().mode==='fight'&&!chessView().paused)document.querySelector('#pause').click();
    }""")
    page.wait_for_function("['ready','error'].includes(document.body.dataset.detail)", timeout=90000)
    info = page.evaluate("""() => {
      if(!chessView().paused)document.querySelector('#pause').click();
      const v=chessView(), c=document.querySelector('#stage canvas'), g=c.getContext('webgl2');
      if (!v.paused || !v.render.hd || v.render.skins.slice().sort().join()!=='Ivory,Onyx')
        throw Error('HD fight not ready');
      return {renderer:g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL),
              size:[g.drawingBufferWidth,g.drawingBufferHeight],samples:g.getParameter(g.SAMPLES)};
    }""")
    check_renderer(info, driver, width, height)
    page.add_style_tag(content='#stage{visibility:hidden}')
    # Shared static scenery. Workers never take their own background screenshots.
    bg_path = work / 'background.png'
    background = bg_path.read_bytes() if bg_path.exists() else page.screenshot(type='png')
    page.evaluate(SETUP, base64.b64encode(background).decode())
    return page, dict(info, chromium=browser.version), background


SETUP = """async data=>{
  const image=new Image();image.src='data:image/png;base64,'+data;await image.decode();
  const c=document.querySelector('#stage canvas'),gl=c.getContext('webgl2'),
        out=document.createElement('canvas'),seek=document.querySelector('#seek');
  out.width=c.width;out.height=c.height;
  const ctx=out.getContext('2d',{alpha:false,willReadFrequently:true});
  const pixels=new Uint8Array(c.width*c.height*4);
  window.shoot=([tick,save])=>{
    const t=performance.now();
    seek.value=tick;seek.dispatchEvent(new Event('input'));
    gl.readPixels(0,0,c.width,c.height,gl.RGBA,gl.UNSIGNED_BYTE,pixels);
    const ms=performance.now()-t,v=chessView();
    if(!v.paused||!v.render.hd||gl.isContextLost()||gl.getError()
       ||Math.abs(v.time-tick*8.755/10000)>.0006)throw Error('Bad WebGL frame at tick '+tick);
    if(!save)return [ms,null];
    ctx.drawImage(image,0,0);ctx.drawImage(c,0,0);
    return [ms,out.toDataURL('image/png').split(',')[1]];
  };
}"""


def capture(runtime, work, driver, width, height, threads, ticks,
            directory, indices, barrier=None, progress=False):
    from playwright.sync_api import sync_playwright
    env = environment(runtime, work, driver, threads)
    flags = ['--disable-dev-shm-usage', '--disable-gpu-sandbox', '--disable-extensions',
             '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
             '--ignore-gpu-blocklist', '--use-gl=angle', '--use-angle=vulkan',
             '--disable-gpu-driver-bug-workarounds']
    errors, timing = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=str(work / 'browser/chromium'),
                                     env=env, args=flags)
        try:
            page, info, bg = open_scene(browser, work, driver, width, height, errors)
            for n in (0, 92, 169):
                page.evaluate('args=>window.shoot(args)', [ticks[n], False])
            if errors:
                raise ValueError(errors[0])
            if barrier is not None:
                barrier.wait(timeout=150)
            start = CLOCK()
            for i, n in enumerate(indices):
                t0 = CLOCK()
                ms, png = page.evaluate('args=>window.shoot(args)', [ticks[n], True])
                if errors:
                    raise ValueError(errors[0])
                with (directory / f'{n:04d}.png').open("xb") as f:
                    f.write(base64.b64decode(png, validate=True))
                timing.append(dict(frame=n, tick=ticks[n], render_ms=round(ms, 3),
                                   wall_ms=round(1000*(CLOCK()-t0), 3)))
                if progress and (i+1) % 25 == 0:
                    import sys
                    print(f'{driver} worker {indices[0]}: {i+1}/{len(indices)}', file=sys.stderr, flush=True)
            end = CLOCK()
            if barrier is None:
                # Only a successful sequential probe may supply a new backdrop.
                (directory / 'background.png').write_bytes(bg)
            return dict(**info, timing=timing, start=start, end=end,
                        bg_sha256=sha256(bg).hexdigest())
        finally:
            browser.close()
