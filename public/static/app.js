// Search form behaviour (plain JavaScript, no dependencies).
(function () {
  const form = document.getElementById('search-form');
  if (!form) return;
  const swap = document.getElementById('swap');
  const criterion = document.getElementById('criterion');
  const weights = document.getElementById('weights');
  const submit = document.getElementById('submit');
  const hint = document.getElementById('class-hint');
  const tierNames = JSON.parse(document.getElementById('tier-names').textContent);
  const modeLabels = { flight: 'Flight', train: 'Train', bus: 'Coach' };

  swap.addEventListener('click', () => {
    const from = form.elements['source'], to = form.elements['destination'];
    [from.value, to.value] = [to.value, from.value];
  });

  // At least one mode must stay selected.
  const modeBoxes = Array.from(form.querySelectorAll('input[name="modes"]'));
  modeBoxes.forEach(box => box.addEventListener('change', () => {
    if (!modeBoxes.some(b => b.checked)) box.checked = true;
    describeClass();
  }));

  // Say which cabin the chosen class means on each selected mode.
  function describeClass() {
    const tier = (form.querySelector('input[name="fare_class"]:checked') || {}).value || 'economy';
    const parts = modeBoxes.filter(b => b.checked).map(b => modeLabels[b.value] + ': ' + tierNames[b.value][tier]);
    hint.textContent = parts.join(', ');
  }
  form.querySelectorAll('input[name="fare_class"]').forEach(r => r.addEventListener('change', describeClass));
  describeClass();

  function syncWeights() { weights.hidden = criterion.value !== 'balanced'; }
  criterion.addEventListener('change', syncWeights);
  syncWeights();

  // Results page on small screens: collapse the form to a one-line summary.
  const toggle = document.getElementById('band-toggle');
  if (toggle && form.classList.contains('collapsible')) {
    form.classList.add('collapsed');
    toggle.addEventListener('click', () => {
      const open = form.classList.toggle('collapsed') === false;
      toggle.setAttribute('aria-expanded', String(open));
      toggle.querySelector('.edit').textContent = open ? 'Hide' : 'Change search';
    });
  }

  form.addEventListener('submit', () => {
    if (!form.checkValidity()) return;
    submit.disabled = true;
    submit.textContent = 'Searching…';
  });
  window.addEventListener('pageshow', () => { submit.disabled = false; submit.textContent = 'Search'; });
})();
