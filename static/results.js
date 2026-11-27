// Results page: select a trip, draw it on the map, Routes/Map switch on small screens.
(function () {
  const routes = JSON.parse(document.getElementById('routes-data').textContent);
  const notices = JSON.parse(document.getElementById('notices-data').textContent);
  const results = document.getElementById('results');
  const trips = Array.from(document.querySelectorAll('.trip'));
  const mapEl = document.getElementById('map');
  const COLORS = { flight: '#3a4fb0', train: '#1d7a4c', bus: '#b5520f' };
  let current = 0, map = null, layer = null, drawing = false;

  if (typeof L === 'undefined') {
    mapEl.innerHTML = '<p class="map-fallback">The map needs an internet connection. The timetable and fares above are complete without it.</p>';
  } else {
    map = L.map(mapEl, { scrollWheelZoom: false, zoomControl: true });
    // Standard OpenStreetMap tiles: free, no API key needed.
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      maxZoom: 12, subdomains: 'abc',
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }).addTo(map);
    layer = L.layerGroup().addTo(map);
    map.on('zoomend', () => { if (!drawing) drawRoute(current, true); });
  }

  function drawRoute(index, keepView) {
    if (!map) return;
    drawing = true;
    layer.clearLayers();
    const route = routes[index], points = [];
    route.legs.forEach(leg => {
      const label = leg.mode_label + (leg.number ? ' ' + leg.number : '') + ': ' + leg.from + ' to ' + leg.to;
      L.polyline([leg.from_pos, leg.to_pos], {
        color: COLORS[leg.mode], weight: 4, opacity: 0.95, dashArray: leg.mode === 'flight' ? '8 8' : null
      }).bindTooltip(label, { sticky: true }).addTo(layer);
      points.push(leg.from_pos, leg.to_pos);
    });
    // Cities on the route: first and last are filled. Labels are placed after the zoom is known.
    const stops = route.cities.map((name, i) => ({
      name, end: i === 0 || i === route.cities.length - 1,
      pos: i < route.legs.length ? route.legs[i].from_pos : route.legs[route.legs.length - 1].to_pos
    }));
    notices.forEach(n => stops.push({ name: n.city, pos: n.city_pos, nearby: true }));
    notices.forEach(n => {
      L.polyline([n.city_pos, n.hub_pos], { color: '#5b6b67', weight: 2, dashArray: '2 6' })
        .bindTooltip(n.city + ' to ' + n.hub + ', about ' + n.km + ' km (not included)', { sticky: true }).addTo(layer);
      points.push(n.city_pos);
    });
    if (!keepView) map.fitBounds(points, { padding: [56, 56], animate: false });

    // Label placement: try above, below, right, left and keep the first spot that does not
    // collide with a label already placed. Ends of the trip are placed first. A label that
    // fits nowhere is shown on hover only, so labels never sit on top of each other.
    const placed = [];
    const order = stops.slice().sort((a, b) => (b.end ? 2 : b.nearby ? 1 : 0) - (a.end ? 2 : a.nearby ? 1 : 0));
    const tries = [['top', [0, -8]], ['bottom', [0, 8]], ['right', [8, 0]], ['left', [-8, 0]]];
    order.forEach(stop => {
      const p = map.latLngToContainerPoint(stop.pos);
      const w = stop.name.length * 7 + 14, h = 20;
      const boxFor = dir => dir === 'top' ? [p.x - w / 2, p.y - 8 - h, w, h] : dir === 'bottom' ? [p.x - w / 2, p.y + 8, w, h]
                          : dir === 'right' ? [p.x + 8, p.y - h / 2, w, h] : [p.x - 8 - w, p.y - h / 2, w, h];
      const hit = b => placed.some(o => b[0] < o[0] + o[2] && o[0] < b[0] + b[2] && b[1] < o[1] + o[3] && o[1] < b[1] + b[3]);
      const spot = tries.find(([dir]) => !hit(boxFor(dir)));
      const marker = L.circleMarker(stop.pos, stop.nearby
        ? { radius: 5, color: '#5b6b67', weight: 2, fillColor: '#fff', fillOpacity: 1 }
        : { radius: stop.end ? 7 : 5, color: '#0e3b34', weight: 2.5, fillColor: stop.end ? '#0e3b34' : '#fff', fillOpacity: 1 });
      if (spot) {
        placed.push(boxFor(spot[0]));
        marker.bindTooltip(stop.name, { permanent: true, direction: spot[0], offset: spot[1], className: 'city-label' });
      } else {
        marker.bindTooltip(stop.name, { direction: 'top', offset: [0, -8], className: 'city-label' });
      }
      marker.addTo(layer);
    });
    drawing = false;
  }

  function select(index) {
    current = index;
    trips.forEach((el, i) => {
      el.classList.toggle('is-selected', i === index);
      el.querySelector('.trip-head').setAttribute('aria-expanded', String(i === index));
    });
    drawRoute(index);
  }
  trips.forEach((el, i) => el.querySelector('.trip-head').addEventListener('click', () => select(i)));

  const tabs = Array.from(document.querySelectorAll('.view-switch [data-view]'));
  tabs.forEach(tab => tab.addEventListener('click', () => {
    results.dataset.view = tab.dataset.view;
    tabs.forEach(t => t.setAttribute('aria-selected', String(t === tab)));
    if (map && tab.dataset.view === 'map') { map.invalidateSize(); drawRoute(current); }
  }));
  window.addEventListener('resize', () => { if (map) map.invalidateSize(); });

  select(0);
})();
