// Veil demo. Every piece of returned or typed text is inserted with textContent or as a text
// node, never parsed as HTML: the page displays arbitrary user input, so it must not be able to
// inject markup. tests/demo/test_app.py fails the build if an HTML-writing API appears here.
(() => {
  'use strict';

  const SAMPLES = {
    support: 'Hi, I\'m Maria Gonzalez (maria@example.com, 415-555-0142). Can you move my delivery to Friday?',
    address: 'Ship to Maria Gonzalez, 742 Evergreen Terrace, Springfield, phone 415-555-0142.',
    log: 'INFO worker-3 user=Maria Gonzalez ip=203.0.113.24 contact maria@example.com upload retried',
    ssn: 'My SSN is 536-22-8741, please update my account.',
    key: 'Deploy failed: key AKIAIOSFODNN7EXAMPLE was rejected for John Smith.',
    clean: 'The quarterly review moved to Thursday. Please send the deliverables and the updated budget by noon.',
  };

  const DESTINATIONS = {
    model: ['Model', 'The prompt the LLM provider receives.'],
    response: ['Response', 'The completion returned to the user.'],
    logs: ['Logs', 'What your log line keeps.'],
    vector_store: ['Vector store', 'What gets embedded and stored.'],
  };

  const OUTCOMES = {
    passed: 'Passed',
    scrubbed: 'Scrubbed',
    blocked: 'Blocked',
    dropped: 'Dropped',
  };

  const ACTIONS = {
    allow: 'allowed',
    redact: 'redacted',
    mask: 'masked',
    hash: 'hashed',
    block: 'blocks',
  };

  const $ = (sel) => document.querySelector(sel);
  const text = $('#text');
  const run = $('#run');
  const count = $('#count');
  const status = $('#status');
  const results = $('#results');
  const tpl = $('#card-tpl');

  const el = (tag, className, content) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined) node.textContent = content;
    return node;
  };

  const updateCount = () => {
    count.textContent = `${text.value.length.toLocaleString()} / 5,000`;
  };

  // Mark each replacement in the scrubbed text. Findings carry offsets into the original, so a
  // replacement's position in the output is its original start plus the change in length of
  // every replacement before it. Spans never overlap, so this is exact.
  const highlighted = (value, findings) => {
    const frag = document.createDocumentFragment();
    const edits = findings
      .filter((f) => f.applied && f.replacement !== null)
      .sort((a, b) => a.start - b.start);
    let shift = 0;
    let last = 0;
    for (const f of edits) {
      const at = f.start + shift;
      if (at > last) frag.append(value.slice(last, at));
      const mark = el('mark', '', f.replacement);
      mark.title = `${f.entity_type}, ${ACTIONS[f.action] || f.action} by ${f.rule}`;
      frag.append(mark);
      last = at + f.replacement.length;
      shift += f.replacement.length - (f.end - f.start);
    }
    if (last < value.length) frag.append(value.slice(last));
    return frag;
  };

  const findingItem = (f, original) => {
    const li = el('li', f.applied ? '' : 'skipped');
    const head = el('div', 'f-head');
    head.append(el('code', 'entity', f.entity_type));
    head.append(el('span', `act act-${f.applied ? f.action : 'none'}`,
      f.applied ? ACTIONS[f.action] || f.action : 'below threshold'));
    li.append(head);
    const span = original.slice(f.start, f.end);
    li.append(el('p', 'f-span', `“${span}” · confidence ${f.confidence.toFixed(2)}`));
    li.append(el('p', 'f-rule', `rule ${f.rule}`));
    if (f.reason) li.append(el('p', 'f-reason', f.reason));
    return li;
  };

  const card = (d, original) => {
    const node = tpl.content.firstElementChild.cloneNode(true);
    const [title, purpose] = DESTINATIONS[d.destination] || [d.destination, ''];
    node.classList.add(`is-${d.outcome}`);
    node.querySelector('h3').textContent = title;
    const badge = node.querySelector('.badge');
    badge.classList.add(d.outcome);
    badge.textContent = OUTCOMES[d.outcome] || d.outcome;
    node.querySelector('.purpose').textContent = purpose;

    const out = node.querySelector('.out');
    if (d.blocked) {
      out.classList.add('refused');
      const blockers = [...new Set(
        d.findings.filter((f) => f.applied && f.action === 'block').map((f) => f.entity_type),
      )];
      out.textContent = d.outcome === 'dropped'
        ? `Nothing is written. The write is skipped because of ${blockers.join(', ')}.`
        : `Nothing is sent. The call is refused because of ${blockers.join(', ')}.`;
    } else {
      out.append(highlighted(d.text, d.findings));
    }

    const details = node.querySelector('.findings');
    const n = d.findings.length;
    details.querySelector('summary').textContent =
      n === 0 ? 'No findings' : `Why: ${n} finding${n === 1 ? '' : 's'}`;
    if (n === 0) details.classList.add('empty');
    const list = details.querySelector('ul');
    for (const f of d.findings) list.append(findingItem(f, original));
    return node;
  };

  const check = async () => {
    const value = text.value;
    if (!value.trim()) {
      status.textContent = 'Type or paste some text first.';
      return;
    }
    run.disabled = true;
    status.textContent = 'Checking…';
    try {
      const res = await fetch('/api/preview', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: value }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        const detail = typeof body.detail === 'string' ? body.detail : 'The text could not be checked.';
        status.textContent = res.status === 422 ? 'Text must be 1 to 5,000 characters.' : detail;
        return;
      }
      results.replaceChildren(...body.destinations.map((d) => card(d, value)));
      results.hidden = false;
      status.textContent = `Checked against the “${body.policy}” policy in ${body.latency_ms} ms.`;
    } catch {
      status.textContent = 'The demo could not be reached. Try again in a moment.';
    } finally {
      run.disabled = false;
    }
  };

  document.querySelectorAll('[data-sample]').forEach((button) => {
    button.addEventListener('click', () => {
      history.replaceState(null, '', `#${button.dataset.sample}`);
      text.value = SAMPLES[button.dataset.sample];
      updateCount();
      check();
    });
  });
  run.addEventListener('click', check);
  text.addEventListener('input', updateCount);
  text.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) check();
  });
  // Open on the sample named in the URL (#ssn, #log, ...), or the one where all four differ.
  const linked = location.hash.slice(1);
  text.value = Object.hasOwn(SAMPLES, linked) ? SAMPLES[linked] : SAMPLES.support;
  updateCount();
  check();
})();
