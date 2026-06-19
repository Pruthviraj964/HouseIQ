/* ────────────────────────────────────────────────────────────
   main.js — HouseIQ frontend
   ──────────────────────────────────────────────────────────── */

async function predictPrice() {
  const btn      = document.getElementById('predictBtn');
  const btnText  = document.getElementById('btnText');
  const spinner  = document.getElementById('btnSpinner');

  // Read inputs
  const payload = {
    area_sqft   : document.getElementById('area').value,
    bedrooms    : document.getElementById('bedrooms').value,
    bathrooms   : document.getElementById('bathrooms').value,
    age_years   : document.getElementById('age').value,
    garage_cars : document.getElementById('garage').value,
    location    : document.getElementById('location').value,
  };

  // Basic client-side guard
  if (!payload.area_sqft || payload.area_sqft < 200) {
    showError('Please enter a valid area (≥ 200 sq ft).');
    return;
  }

  // Loading state
  btnText.textContent = 'Predicting…';
  spinner.classList.remove('hidden');
  btn.disabled = true;
  hideAll();

  try {
    const res  = await fetch('/predict', {
      method : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body   : JSON.stringify(payload),
    });
    const data = await res.json();

    if (!res.ok || data.error) throw new Error(data.error || 'Prediction failed');

    showResult(data, payload);
  } catch (err) {
    showError(err.message);
  } finally {
    btnText.textContent = 'Predict Price';
    spinner.classList.add('hidden');
    btn.disabled = false;
  }
}

function showResult(data, inputs) {
  hideAll();

  document.getElementById('resultPrice').textContent = data.formatted;
  document.getElementById('confBar').style.width = '98.5%';

  // Build breakdown chips
  const bd = document.getElementById('breakdown');
  const labels = {
    area_sqft   : ['Area',     `${Number(inputs.area_sqft).toLocaleString()} sqft`],
    bedrooms    : ['Beds',     inputs.bedrooms],
    bathrooms   : ['Baths',    inputs.bathrooms],
    age_years   : ['Age',      `${inputs.age_years} yrs`],
    garage_cars : ['Garage',   `${inputs.garage_cars} cars`],
    location    : ['Location', inputs.location],
  };
  bd.innerHTML = Object.values(labels).map(([lbl, val]) =>
    `<div class="breakdown-item"><div class="bd-label">${lbl}</div><div class="bd-val">${val}</div></div>`
  ).join('');

  document.getElementById('resultContent').classList.remove('hidden');
  document.getElementById('resultContent').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function showError(msg) {
  hideAll();
  document.getElementById('errorMsg').textContent = msg;
  document.getElementById('resultError').classList.remove('hidden');
}

function hideAll() {
  document.getElementById('placeholder').classList.add('hidden');
  document.getElementById('resultContent').classList.add('hidden');
  document.getElementById('resultError').classList.add('hidden');
}

// Animate confidence bar on page load (demo purposes)
window.addEventListener('load', () => {
  document.querySelectorAll('input').forEach(el => {
    el.addEventListener('keydown', e => { if (e.key === 'Enter') predictPrice(); });
  });
});
