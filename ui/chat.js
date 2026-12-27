() => {
  const root = document.querySelector('#app-shell')
  const input = root.querySelector('textarea')
  const send = root.querySelector('[type=submit]')
  const log = root.querySelector('#conversation')
  const threads = root.querySelector('#threads')
  const search = root.querySelector('[type=search]')
  const narrow = matchMedia('(max-width:760px)')
  const prefix = 'guftagu.chat.'
  const chats = new Map()
  let active = null
  let history = []
  let request = null

  function resize() {
    input.style.height = 'auto'
    input.style.height = Math.min(input.scrollHeight, 168) + 'px'
    send.disabled = !!request || !input.value.trim()
  }

  function message(role, text) {
    const row = document.createElement('div')
    row.className = role
    row.setAttribute('aria-label', role === 'user' ? 'You' : 'Guftagu')
    row.dir = 'auto'
    row.textContent = text
    log.append(row)
    log.scrollTop = log.scrollHeight
    return row
  }

  function finish() {
    request?.events?.close()
    request = null
    resize()
  }

  function failure(row, prompt) {
    row.textContent = 'Could not generate a reply. Try a shorter message or check the local server.'
    row.className = 'failure'
    if (!input.value) input.value = prompt
    finish()
  }

  root.querySelector('#composer').onsubmit = async (event) => {
    event.preventDefault()
    const prompt = input.value.trim()
    if (!prompt || request) return
    const turn = {}
    request = turn
    root.classList.add('chatting')
    message('user', prompt)
    const row = message('pending', 'Thinking…')
    input.value = ''
    resize()
    input.focus()
    try {
      const endpoint = '/gradio_api/call/chat'
      const response = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: [history, prompt] }),
      })
      if (!response.ok) throw Error(response.statusText)
      const { event_id } = await response.json()
      if (request !== turn) return
      const events = (turn.events = new EventSource(endpoint + '/' + event_id))
      events.addEventListener('generating', (event) => {
        if (request !== turn) return
        const [partial] = JSON.parse(event.data)
        row.className = 'streaming'
        row.textContent = partial
        log.scrollTop = log.scrollHeight
      })
      events.addEventListener('complete', (event) => {
        if (request !== turn) return
        const [answer] = JSON.parse(event.data)
        if (!answer) return failure(row, prompt)
        history.push({ role: 'user', content: prompt }, { role: 'assistant', content: answer })
        save()
        row.className = 'assistant'
        row.textContent = answer
        log.scrollTop = log.scrollHeight
        finish()
      })
      events.onerror = () => {
        if (request === turn) failure(row, prompt)
      }
    } catch (error) {
      if (request === turn) failure(row, prompt)
    }
  }

  input.oninput = resize
  input.onkeydown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
      event.preventDefault()
      if (!send.disabled) send.click()
    }
  }
  for (const button of root.querySelectorAll('[data-example]')) {
    button.onclick = () => {
      input.value = button.dataset.example
      resize()
      input.focus()
    }
  }
  function warn() {
    root.querySelector('#warning').hidden = false
    root.querySelector('.privacy').textContent = 'Browser storage unavailable'
  }

  function save() {
    active ??= crypto.randomUUID()
    const chat = { messages: history, updated: Date.now() }
    chats.set(active, chat)
    try {
      localStorage.setItem(prefix + active, JSON.stringify(chat))
    } catch {
      warn()
    }
    root.querySelector('#title').textContent = history[0].content
    render()
  }

  function render() {
    const query = search.value.trim().toLowerCase()
    threads.replaceChildren()
    for (const [id, chat] of [...chats].sort((a, b) => b[1].updated - a[1].updated)) {
      if (!chat.messages.some((m) => m.content.toLowerCase().includes(query))) continue
      const item = document.createElement('div')
      item.className = 'thread' + (id === active ? ' selected' : '')
      const open = document.createElement('button')
      open.className = 'open-chat'
      open.dir = 'auto'
      open.textContent = chat.messages[0].content
      open.title = open.textContent
      if (id === active) open.setAttribute('aria-current', 'true')
      open.onclick = () => select(id)
      const remove = document.createElement('button')
      remove.className = 'delete-chat'
      remove.setAttribute('aria-label', 'Delete chat: ' + open.title)
      remove.innerHTML = '<svg viewBox="0 0 24 24"><use href="#trash"/></svg>'
      remove.onclick = () => {
        if (!confirm('Delete this chat from this browser? This cannot be undone.')) return
        try {
          localStorage.removeItem(prefix + id)
        } catch {
          warn()
          return
        }
        chats.delete(id)
        if (active === id) select(null)
        else render()
      }
      item.append(open, remove)
      threads.append(item)
    }
    if (!threads.childElementCount) {
      const empty = document.createElement('p')
      empty.className = 'empty'
      empty.textContent = query ? 'No matching chats' : 'No conversations yet'
      threads.append(empty)
    }
  }

  function sidebar(show) {
    root.classList.toggle('closed', !show)
    root.querySelector('main').inert = show && narrow.matches
    if (show && narrow.matches) root.querySelector('#close-sidebar').focus()
  }

  function select(id) {
    finish()
    active = id
    history = chats.get(id)?.messages || []
    log.replaceChildren()
    root.classList.toggle('chatting', !!history.length)
    root.querySelector('#title').textContent = history[0]?.content || ''
    for (const m of history) message(m.role, m.content)
    input.value = search.value = ''
    resize()
    render()
    if (narrow.matches) sidebar(false)
    if (!narrow.matches) input.focus()
  }

  root.querySelector('#new-chat').onclick = () => select(null)
  root.querySelector('#open-sidebar').onclick = () => sidebar(true)
  root.querySelector('#close-sidebar').onclick = root.querySelector('#shade').onclick = () => {
    sidebar(false)
    root.querySelector('#open-sidebar').focus()
  }
  narrow.onchange = () => sidebar(!narrow.matches)
  root.onkeydown = (event) => {
    if (event.key === 'Escape' && narrow.matches) sidebar(false)
  }
  search.oninput = render
  const theme = root.querySelector('#theme')
  theme.onclick = () => {
    const night = root.classList.toggle('night')
    theme.setAttribute('aria-pressed', night)
    try {
      localStorage.setItem('guftagu.theme', night ? 'night' : 'day')
    } catch {
      warn()
    }
  }
  try {
    if (localStorage.getItem('guftagu.theme') === 'night') {
      root.classList.add('night')
      theme.setAttribute('aria-pressed', true)
    }
    for (const key of Object.keys(localStorage)) {
      if (!key.startsWith(prefix)) continue
      try {
        const chat = JSON.parse(localStorage.getItem(key))
        const rows = chat.messages
        if (
          !Array.isArray(rows) ||
          !rows.length ||
          rows.length % 2 ||
          !rows.every(
            (m, i) => m.role === (i % 2 ? 'assistant' : 'user') && typeof m.content === 'string',
          )
        ) {
          throw Error('Invalid chat')
        }
        chats.set(key.slice(prefix.length), chat)
      } catch {
        warn()
      }
    }
  } catch {
    warn()
  }
  sidebar(!narrow.matches)
  render()
  resize()
}
