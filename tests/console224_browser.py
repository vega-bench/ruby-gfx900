"""Optional offline browser tests. Install nothing here. Set RUBY_BROWSER to a local Chromium if needed."""
import os
import math
import time
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright, expect
from console224_test import fixture
from plan224_test import model_file


def run():
    with fixture() as (srv, calls), sync_playwright() as pw:
        # A short simulated trace makes both lines and gaps visible without spending a
        # minute waiting for the browser. Never seed a production monitor.
        monitor = srv.monitor
        monitor.snapshot()
        with monitor.lock:
            for counters, samples in monitor.prev.values():
                end = time.time()
                samples.clear()
                for i in range(40):
                    decode = 61 + 10*math.sin(i/4) + 3*math.cos(i*1.5) - (19 if i in (10,11,30) else 0)
                    samples.append([end-2*(40-i), round(decode,1), 38+(i%4)*4])
            monitor.last -= 2
        browser = pw.chromium.launch(executable_path=os.getenv("RUBY_BROWSER") or None,
                                     args=["--disable-gpu","--disable-background-networking"])
        for w,h in ((1366,840),(390,844)):
            p = browser.new_page(viewport={"width":w,"height":h})
            p.set_default_timeout(6500)
            errors = []
            p.on("pageerror", lambda e: errors.append(str(e)))
            p.goto("http://127.0.0.1:%s/" % srv.server_port)
            p.fill('[name=key]', 'wrong')
            p.press('[name=key]', 'Enter')
            expect(p.locator('#error')).to_contain_text('API key')
            p.fill('[name=key]', 'fixture-user')
            p.click('#login button')
            expect(p.locator('header h1')).to_have_text('Overview')
            expect(p.locator('#status')).to_contain_text('simulation')
            expect(p.locator('#model')).to_have_value('qwen4-35b')
            expect(p.locator('.chart').first).to_be_visible(timeout=9000)
            assert p.locator('.chart').count() == 2 and p.locator('.gpu .bar').count() == 2
            if len(sys.argv)>1:
                p.screenshot(path=str(Path(sys.argv[1]) / ("console-%s.png" % w)),full_page=True)
            p.route('**/ruby/v1/overview', lambda route: route.abort())
            p.click('[data-act=refresh]')
            expect(p.locator('#status')).to_contain_text('offline')
            p.unroute('**/ruby/v1/overview')
            p.click('[data-act=refresh]')
            expect(p.locator('#status')).to_contain_text('simulation')
            p.select_option('#model','qwen3.8-27b')
            p.click('[data-act=refresh]')
            expect(p.locator('#model')).to_have_value('qwen3.8-27b')
            for tab in ('Models','Requests','Performance','Playground','Settings','Diagnostics','Overview'):
                p.click('nav a[href="#'+tab+'"]')
                expect(p.locator('header h1')).to_have_text(tab)
                assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth"),tab
                if tab=='Requests':
                    expect(p.locator('#view')).to_contain_text('admin key')
                if tab=='Playground':
                    p.fill('textarea','<img src=x>')
                    p.click('#play .primary')
                    expect(p.locator('#reply')).to_have_text('Simulated reply')
                    p.fill('textarea','follow up')
                    with p.expect_request("**/ruby/v1/play") as turn:
                        p.press('textarea','Control+Enter')
                    assert turn.value.post_data_json["messages"] == [
                        {"role":"user","content":"<img src=x>"},
                        {"role":"assistant","content":"Simulated reply"},
                        {"role":"user","content":"follow up"}]
                    expect(p.locator('#reply')).to_have_text('Simulated reply (turn 2)')
                    assert not p.locator('#conversation img').count()
                    p.select_option('#chatModel','qwen4-35b')
                    expect(p.locator('#history')).to_be_empty()
                    p.select_option('#chatModel','qwen3.8-27b')
                    expect(p.locator('#history')).to_contain_text('follow up')
                    p.click('[data-act=new-chat]')
                    expect(p.locator('#history')).to_be_empty()
                    p.route('**/ruby/v1/play',lambda route: route.fulfill(status=503,body='{}'))
                    p.fill('textarea','keep this draft')
                    p.click('#play .primary')
                    expect(p.locator('#turnNote')).to_contain_text('503')
                    expect(p.locator('textarea')).to_have_value('keep this draft')
                    p.unroute('**/ruby/v1/play')
                if tab=='Settings':
                    p.select_option('#planModel','qwen4-35b')
                    p.select_option('[name=mtp]','0')
                    p.click('#plan button')
                    expect(p.locator('#result')).to_contain_text('Estimated to fit')
                if tab=='Diagnostics':
                    p.click('[data-act=preview]')
                    expect(p.locator('#report')).to_contain_text('schema_version')
                    assert 'fixture' not in p.locator('#report').inner_text()
            p.click('[data-act=logout]')
            expect(p.locator('#login')).to_be_visible()
            assert p.evaluate("!localStorage.length && !sessionStorage.length")
            src, dst = ("qwen4-35b", "qwen3.8-27b") if w>500 else ("qwen3.8-27b", "qwen4-35b")
            p.fill('[name=key]', 'fixture-user')
            p.fill('[name=admin]', 'fixture-admin')
            p.click('#login button')
            p.click('nav a[href="#Requests"]')
            p.select_option('#filterModel','qwen4-35b')
            p.select_option('#filterState','queued')
            p.fill('#filterId','abc')
            p.click('#refresh')
            expect(p.locator('#filterId')).to_have_value('abc')
            expect(p.locator('#filterState')).to_have_value('queued')
            p.click('nav a[href="#Models"]')
            model_file(Path(srv.router.mdir) / ('sample-%d.gguf' % w))
            p.click('[data-install-op=discover]')
            local=p.locator('[data-install-form=register]')
            local.locator('select[name=id]').select_option(index=1)
            local.locator('[name=name]').fill('model-%d' % w)
            p.click('#refresh')
            expect(local.locator('[name=name]')).to_have_value('model-%d' % w)
            local.locator('button').click()
            expect(p.locator('[data-install-message=local]')).to_contain_text('Saved model-%d' % w)
            p.click('[data-install-op=catalog]')
            catalog=p.locator('[data-install-form=preview]')
            catalog.locator('select[name=model]').select_option('qwen3-embedding')
            catalog.locator('button').click()
            expect(p.locator('.install-preview')).to_contain_text('disabled in simulation')
            assert not p.locator('[data-install-op=download]').count()
            assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            p.click('[data-act=files][data-id="'+src+'"]')
            expect(p.locator('#view')).to_contain_text('missing or unreadable' if w>500 else 'Total on disk')
            p.click('nav a[href="#Settings"]')
            expect(p.locator('[name=weights_gib]')).to_be_disabled()
            p.select_option('[name=source]','estimate')
            expect(p.locator('[name=weights_gib]')).to_be_enabled()
            model_file(Path(srv.router.mdir)/'27.gguf')
            p.select_option('#planModel','qwen3.8-27b')
            p.select_option('[name=source]','file')
            p.fill('[name=ctx]',str(8192+w))
            p.select_option('[name=mtp]','0')
            p.click('#plan button')
            p.click('[data-act=save-profile]')
            p.click('#confirm .primary')
            expect(p.locator('#notice')).to_contain_text('Settings saved')
            import json
            assert json.loads(Path(srv.router.registry_path).read_bytes())['models']['qwen3.8-27b']['ctx']==8192+w
            assert srv.router.backends['qwen3.8-27b'].entry['ctx']==32768
            assert p.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            p.click('nav a[href="#Diagnostics"]')
            p.click('[data-act=doctor]')
            expect(p.locator('#checks')).to_contain_text('No devices were checked')
            p.click('nav a[href="#Models"]')
            p.click('[data-act=switch][data-id="'+src+'"]')
            p.select_option('#confirm [name=target]', dst)
            p.click('#confirm .primary')
            expect(p.locator('#notice')).to_contain_text('Default model changed to '+dst)
            assert srv.router.default == dst
            p.click('[data-act=logout]')
            assert not errors,errors
            print("PASS",w,"seven views, multi-turn, isolation, draft, registry, catalog, profile save, diagnostics, switch")
            p.close()
        browser.close()


if __name__ == "__main__":
    run()
