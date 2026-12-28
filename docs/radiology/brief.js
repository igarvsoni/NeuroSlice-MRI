'use strict';
// The existing public preview is a sheet of four columns and 17 synthetic slices.
const scan = document.querySelector('#scan');
const slice = document.querySelector('#slice');
const choices = Array.from(document.querySelectorAll('.switches button'));
const prev = document.querySelector('#prev');
const next = document.querySelector('#next');
let channel = 1;
function display() {
  const n = slice.valueAsNumber;
  const label = choices[channel].textContent;
  scan.style.backgroundPosition = (100*channel/3)+'% '+(100*(n-1)/16)+'%';
  scan.setAttribute('aria-label', 'Synthetic axial '+label+' illustration, slice '+n+' of 17');
  document.querySelector('#contrast').textContent = label;
  document.querySelector('#position').textContent = String(n).padStart(2,'0')+' / 17';
  prev.disabled = n === 1;
  next.disabled = n === 17;
  choices.forEach((btn,i) => btn.setAttribute('aria-pressed', String(channel===i)));
}
choices.forEach((btn,i) => btn.onclick = () => { channel=i; display(); });
prev.onclick = () => { slice.stepDown(); display(); };
next.onclick = () => { slice.stepUp(); display(); };
slice.oninput = display;
display();
let closed = [];
window.addEventListener('beforeprint', () => {
  closed = Array.from(document.querySelectorAll('details:not([open])'));
  closed.forEach(item => item.open = true);
});
window.addEventListener('afterprint', () => closed.forEach(item => item.open = false));
document.querySelector('#print').onclick = () => window.print();
