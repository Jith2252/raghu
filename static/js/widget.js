/* Floating support-assistant widget (bottom-right on every page except /assistant). */
(function () {
  const fab = $('#cw-fab'), panel = $('#cw-panel'), msgs = $('#cw-msgs'), form = $('#cw-form'), input = $('#cw-q');
  fab.addEventListener('click', () => { panel.classList.toggle('hidden'); if (!panel.classList.contains('hidden')) input.focus(); });
  $('#cw-close').addEventListener('click', () => panel.classList.add('hidden'));

  function add(cls, text, sources) {
    const d = document.createElement('div'); d.className = 'msg ' + cls;
    d.textContent = text.replace(/^Most relevant passage from the documents:\s*\n*>\s*/, '');
    if (sources && sources.length) {
      const s = document.createElement('div'); s.className = 'src';
      s.innerHTML = '<b>Sources:</b> ' + [...new Set(sources.map(x => esc(x.source)))].join(', ');
      d.appendChild(s);
    }
    msgs.appendChild(d); msgs.scrollTop = msgs.scrollHeight; return d;
  }

  form.addEventListener('submit', async e => {
    e.preventDefault();
    const q = input.value.trim(); if (!q) return;
    add('user', q); input.value = '';
    const wait = add('bot', 'Searching the documents...');
    try {
      const r = await api('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({question: q})});
      wait.remove(); add('bot', r.answer, r.sources);
    } catch (err) { wait.remove(); add('bot', 'Sorry, something went wrong: ' + err.message); }
  });
})();
