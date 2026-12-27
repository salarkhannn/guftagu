from pathlib import Path
import json
from playwright.sync_api import sync_playwright
evidence=Path("evidence")
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="chrome")
    for w,h,qs in [(1280,850,["ہیلو، آپ کیسے ہیں؟","How are you today?"]), (390,844,["Aap kaise hain?","Hello, how are you?"])]:
        page=browser.new_page(viewport={"width":w,"height":h})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda m:errors.append(m.text) if m.type=='error' else None)
        page.goto("http://127.0.0.1:7862",wait_until="networkidle")
        box=page.locator("#app-shell textarea")
        box.wait_for()
        assert "guftagu-v4" in page.locator("#app-shell .model").inner_text().lower()
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=evidence/f"demo-{w}.png")
        turns=[]
        for i,q in enumerate(qs):
            box.fill(q)
            box.press("Enter")
            row=page.locator("#conversation .assistant, #conversation .failure").nth(i)
            row.wait_for(timeout=300000)
            assert row.get_attribute('class')=='assistant'
            turns.append([q,row.inner_text()])
            print(w,turns[-1],flush=True)
        page.screenshot(path=evidence/f"chat-{w}.png")
        if page.locator("#open-sidebar").is_visible():
            page.locator("#open-sidebar").click()
        page.locator("#new-chat").click()
        assert page.locator("#conversation .assistant").count()==0
        (evidence/f'browser-{w}.json').write_text(json.dumps(dict(turns=turns,errors=errors),ensure_ascii=False,indent=2))
        assert not errors,errors
        page.close()
    browser.close()
