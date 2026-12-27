"""Integration check against a running local Guftagu server, in a fresh profile."""

import sys
from playwright.sync_api import sync_playwright, expect

with sync_playwright() as pw:
    browser = pw.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": 1440, "height": 920})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(sys.argv[1], wait_until="networkidle")
    root = page.locator("#app-shell")
    editor = root.locator("textarea")
    chats = root.locator("#threads .open-chat")
    replies = root.locator("#conversation .assistant")

    def ask(text):
        editor.fill(text)
        with page.expect_request("**/gradio_api/call/chat") as sent:
            editor.press("Enter")
        payload = sent.value.post_data_json["data"]
        expect(replies).to_have_count(len(payload[0]) // 2 + 1, timeout=180000)
        return payload

    def capture(name):
        expect(root).to_be_visible()
        page.evaluate("document.fonts.ready")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.screenshot(path=f"/tmp/guftagu-{name}.png")

    capture("start")
    expect(root.locator("#threads")).to_be_attached()
    first = "Hello <b>friend</b>"
    assert ask(first) == [[], first]
    answer = replies.first.inner_text()
    assert answer and not root.locator(".user b").count()
    root.locator("#new-chat").click()
    assert ask("سلام") == [[], "سلام"]
    page.reload(wait_until="networkidle")
    expect(chats).to_have_count(2)
    search = root.locator("input[type=search]")
    search.fill("friend")
    expect(chats).to_have_count(1)
    chats.first.click()
    expect(replies.first).to_have_text(answer)
    assert ask("How are you?")[0] == [
        dict(role="user", content=first),
        dict(role="assistant", content=answer),
    ]
    capture("history")
    chats.first.hover()
    page.once("dialog", lambda d: d.accept())
    root.locator(".delete-chat").first.click()
    page.reload(wait_until="networkidle")
    expect(chats).to_have_count(1)
    root.locator("#new-chat").click()
    page.set_viewport_size({"width": 390, "height": 844})
    capture("mobile")
    root.locator("#open-sidebar").click()
    expect(chats.first).to_be_in_viewport()
    chats.first.click()
    expect(replies).to_have_count(1)
    capture("phone-reply")
    assert not errors, errors
    browser.close()
