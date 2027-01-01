"""Kiểm thử giao diện offline và Streamlit bằng Chromium."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import os, socket, subprocess, time, urllib.request
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]

def exercise(page, url):
    checks = json.loads((root / 'models' / 'demo.json').read_text(encoding='utf-8'))
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(url)
    page.set_default_timeout(15000)
    find = page.locator
    find('#shop[data-ready=true]').wait_for()
    def click(action):
        find(f'[data-do="{action}"]').first.click()
    def rec_ids():
        return find('#feed article').evaluate_all('(els) => els.map(el => Number(el.dataset.item))')
    expected = [id for id, _ in checks['checks'][0]['top']]
    assert rec_ids() == expected[:5]
    click('next')
    assert rec_ids() == expected[5:10]
    click('prev')
    click('heart')
    click('favorites')
    assert find('#products article').count() == 1
    click('home')
    find('#hero .dark').click()
    click('qtyUp')
    click('buy')
    assert find('#qty').inner_text() == '2'
    assert rec_ids()[0] == 461686
    click('cart')
    click('cartDown')
    click('pay')
    click('close')
    assert find('#qty').inner_text() == '0'
    click('model')
    find('#hide').check()
    assert 461686 not in rec_ids() and len(rec_ids()) == 5
    find('#topk').select_option(label='10')
    find('#algo').select_option('co')
    page.locator('[data-tab="compare"]').click()
    assert find('button.compare').count() == 20
    page.locator('[data-tab="cold"]').click()
    find('#example').select_option('1')
    assert find('dialog .line').count() == 21
    page.locator('[data-tab="scores"]').click()
    assert find('dialog .measure').count() == 3
    page.locator('[data-tab="session"]').click()
    click('sample')
    assert rec_ids() == [id for id,_ in checks['checks'][2]['top'][:5]]
    click('model')
    click('reset')
    click('close')
    assert rec_ids() == expected[:5]
    search = find('#shop .search input')
    search.fill('tai nghe')
    assert 'Tai nghe' in find('#products .name').first.inner_text()
    search.fill('461686')
    assert find('#products article').count() == 1
    search.fill('999999999')
    assert find('.empty').count() == 1
    search.fill('')
    page.set_viewport_size({'width':390,'height':844})
    page.wait_for_function("() => innerWidth===390")
    find('#feed article').nth(2).wait_for(state='detached')
    assert rec_ids() == expected[:2]
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    click('model')
    find('[data-tab="compare"]').click()
    assert find('dialog').evaluate('(d) => d.scrollWidth <= d.clientWidth')
    assert not errors, errors

def test_demo():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        dest = Path(tmp) / 'Sloppee.html'
        subprocess.run([sys.executable, 'app/app.py', '--export', str(dest)], cwd=root, check=True)
        browser = pw.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'), args=['--disable-gpu'])
        page = browser.new_page(viewport={'width':1440, 'height':900})
        exercise(page, dest.as_uri())
        with socket.socket() as s:
            s.bind(('127.0.0.1',0))
            port = s.getsockname()[1]
        url = f'http://127.0.0.1:{port}'
        server = subprocess.Popen([sys.executable,'-m','streamlit','run','app/app.py','--server.headless=true',
                                   '--server.address=127.0.0.1',f'--server.port={port}','--browser.gatherUsageStats=false'],
                                  cwd=root,stdout=subprocess.DEVNULL)
        try:
            for attempt in range(100):
                try:
                    with urllib.request.urlopen(url+'/_stcore/health',timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.2)
            else:
                raise RuntimeError('Streamlit không khởi động.')
            page.set_viewport_size({'width':1440, 'height':900})
            exercise(page, url)
        finally:
            server.terminate()
            server.wait(timeout=15)
            browser.close()

if __name__ == '__main__':
    test_demo()
    print("Sloppee chạy được trên HTML và Streamlit, ở cả hai kích thước màn hình.")
