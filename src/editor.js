'use strict';

const inkData = JSON.parse(document.getElementById('ink-data').textContent);
const example = 'Today I write in my own handwriting.\n\nEvery word has its own character.\nMy letters vary a little as I write, just like in my notes.\n\nWhat would you like to write today?';
const paperSizes = { A5: [148, 210], A4: [210, 297] };
const margin = 11;
const controls = Object.fromEntries([
  'text', 'example', 'clear', 'chars', 'warning', 'variant', 'paper', 'size', 'size-value', 'linear', 'download',
  'download-label', 'previous', 'next', 'page-number', 'zoom', 'canvas', 'sheet', 'paper-dimensions', 'export-status',
  'size-label', 'fit', 'fit-options', 'target', 'grid-mode', 'grid-options', 'grid-cell', 'grid-x', 'grid-y', 'fit-result',
].map(id => [id, document.getElementById(id)]));

let layout;
let visiblePage = 0;
let pendingFrame = 0;

function* wordSpaceWidths() {
  let seed = 0x35a183f5;
  const normal = [0.84, 0.92, 1, 1.08, 1.16];
  const short = [0.65, 0.69, 0.73, 0.77, 0.81];
  const queues = [[], []];
  const last = [];
  let shortWasLast = false;

  function randomIndex(size) {
    seed ^= seed << 13;
    seed ^= seed >>> 17;
    seed ^= seed << 5;
    return (seed >>> 0) % size;
  }

  while (true) {
    let shortAt = randomIndex(4);
    if (shortAt === 0 && shortWasLast) shortAt = 1 + randomIndex(3);
    shortWasLast = shortAt === 3;
    for (let position = 0; position < 4; position++) {
      const group = position === shortAt ? 1 : 0;
      const queue = queues[group];
      if (!queue.length) {
        queue.push(...(group ? short : normal));
        for (let i = queue.length - 1; i > 0; i--) {
          const j = randomIndex(i + 1);
          [queue[i], queue[j]] = [queue[j], queue[i]];
        }
        if (queue[0] === last[group]) [queue[0], queue[1]] = [queue[1], queue[0]];
      }
      last[group] = queue.shift();
      yield last[group];
    }
  }
}

function snapUp(value, cell, origin = 0) {
  return origin + Math.max(0, Math.ceil((value - origin) / cell - 1e-8)) * cell;
}

function paginate(rows, firstLine, lastLine, step, grid, scale, paragraphGap, target) {
  if (!rows.length) return { pages: [[]], minimum: 0 };
  const capacity = lastLine - firstLine;
  const positions = [0];
  for (let i = 1; i < rows.length; i++) {
    const clearance = (rows[i - 1].bottom - rows[i].top) * scale + 0.4;
    const advance = grid ? Math.max(step, snapUp(clearance, grid.cell)) : step;
    positions.push(positions[i - 1] + advance + rows[i].blankLines * paragraphGap);
  }

  // The furthest fitting row helps calculate how many pages remain.
  const ends = [];
  for (let start = 0, end = 0; start < rows.length; start++) {
    end = Math.max(start + 1, end);
    while (end < rows.length && positions[end] - positions[start] <= capacity + 1e-7) end++;
    ends[start] = end;
  }
  const minimum = [0];
  minimum[rows.length] = 0;
  for (let i = rows.length - 1; i >= 0; i--) minimum[i] = 1 + minimum[ends[i]];
  const balance = target >= minimum[0] && target <= rows.length;
  const pages = [];
  for (let start = 0, remaining = target; start < rows.length; remaining--) {
    let end = ends[start];
    if (balance && remaining > 1) {
      const ideal = (positions.at(-1) - positions[start] + step) / remaining;
      let best = Infinity;
      for (let cut = start + 1; cut <= ends[start] && cut <= rows.length - remaining + 1; cut++) {
        if (minimum[cut] > remaining - 1) continue;
        const height = positions[cut - 1] - positions[start] + step;
        const score = Math.abs(height - ideal) + (rows[cut].blankLines ? 0 : step * 1.4);
        if (score < best) {
          best = score;
          end = cut;
        }
      }
    }
    pages.push(rows.slice(start, end).flatMap((row, i) => row.glyphs.map(item => ({
      ...item, y: firstLine + positions[start + i] - positions[start],
    }))));
    start = end;
  }
  return { pages, minimum: minimum[0] };
}

function compose(text, [width, height], scale, profile, options = {}) {
  const { grid, target = 0, gapFactor = 1 } = options;
  const left = grid ? snapUp(margin, grid.cell, grid.x) : margin;
  const firstLine = grid ? snapUp(margin + 5.2 * scale, grid.cell, grid.y) : margin + 5 * scale;
  const gap = 0.32 * scale;
  const wordSpace = 2.92 * scale;
  const widths = wordSpaceWidths();
  let nextWidth = widths.next().value;
  const step = grid ? Math.max(1, Math.round(7.2 * scale / grid.cell)) * grid.cell : 7.2 * scale;
  const paragraphGap = grid ? Math.round(step * gapFactor / grid.cell) * grid.cell : step * gapFactor;
  const rows = [];
  const missing = new Set();
  const used = new Map();
  let x = left;
  let glyphsOnRow = [];
  let rowTop = 0;
  let rowBottom = 0;
  let blankBefore = 0;
  let pendingSpace = 0;
  let variableSpace = false;

  function lineBreak(blankLines = 0) {
    if (glyphsOnRow.length) {
      rows.push({ glyphs: glyphsOnRow, top: rowTop, bottom: rowBottom, blankLines: blankBefore });
      glyphsOnRow = [];
      rowTop = rowBottom = 0;
      blankBefore = 0;
    }
    if (rows.length) blankBefore += blankLines;
    x = left;
    pendingSpace = 0;
    variableSpace = false;
  }

  function getGlyph(char) {
    const forms = inkData[char];
    if (!forms) {
      missing.add(char);
      return null;
    }
    if (profile !== 'mix') return forms[profile === 'A' ? 0 : profile === 'B' ? 1 : 2] || forms[0];
    const count = used.get(char) || 0;
    used.set(char, count + 1);
    return forms[(count + char.codePointAt(0)) % forms.length];
  }

  const clean = text.normalize('NFC').replace(/\r\n?/g, '\n').replace(/\n[^\S\n]+(?=\n)/g, '\n');
  for (const token of clean.match(/\n+|[^\S\n]+|\S+/gu) || []) {
    if (token[0] === '\n') {
      lineBreak(token.length - 1);
      continue;
    }
    if (/^\s/u.test(token)) {
      variableSpace = token === ' ' && x > left;
      pendingSpace = variableSpace ? wordSpace * nextWidth
        : Array.from(token).reduce((sum, c) => sum + wordSpace * (c === '\t' ? 4 : 1), 0);
      continue;
    }
    const glyphs = Array.from(token, getGlyph);
    const measures = glyphs.map(g => (g ? Math.max(g.w * scale, 0.22) : 1.7 * scale) + gap);
    const wordWidth = measures.reduce((sum, v) => sum + v, 0) - gap;
    const room = width - margin - left;
    if (x > left && x + pendingSpace + wordWidth > width - margin) lineBreak();
    if (variableSpace) nextWidth = widths.next().value;
    x += Math.min(pendingSpace, Math.max(0, width - margin - x - Math.min(room, wordWidth)));
    pendingSpace = 0;
    variableSpace = false;
    for (let i = 0; i < glyphs.length; i++) {
      if (x > left && x + measures[i] - gap > width - margin) lineBreak();
      const g = glyphs[i];
      glyphsOnRow.push({ g, x });
      rowTop = Math.min(rowTop, g?.top ?? -2.3);
      rowBottom = Math.max(rowBottom, g?.bottom ?? 0);
      x += measures[i];
    }
  }
  lineBreak();
  const plan = paginate(rows, firstLine, height - margin - 1.7 * scale, step, grid, scale, paragraphGap, target);
  return { ...plan, rowCount: rows.length, missing, width, height, scale, left, firstLine, step, grid, paragraphGap };
}

function fitToPages(text, dimensions, preferred, profile, grid, target) {
  if (!target || !text.trim()) return compose(text, dimensions, preferred / 100, profile, { grid });
  const sizes = Array.from({ length: 33 }, (_, i) => 70 + i * 5);
  sizes.sort((a, b) => Math.abs(a - preferred) - Math.abs(b - preferred) || b - a);
  let fallback;
  let nearest = Infinity;
  for (const size of sizes) {
    let previousGap;
    for (const gapFactor of [1, .75, .5, .25, 0]) {
      const plan = compose(text, dimensions, size / 100, profile, { grid, target, gapFactor });
      if (plan.rowCount < target) {
        if (!fallback) fallback = plan;
        break;
      }
      if (plan.paragraphGap === previousGap) continue;
      previousGap = plan.paragraphGap;
      if (plan.pages.length === target) return plan;
      const difference = Math.abs(plan.pages.length - target);
      if (difference < nearest) {
        fallback = plan;
        nearest = difference;
      }
    }
  }
  return fallback;
}

function drawing(state, page, { guides = false, lines = false } = {}) {
  const { width, height, scale, pages, firstLine, step, grid } = state;
  const mm = n => Number(n.toFixed(3));
  let svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}mm" height="${height}mm" viewBox="0 0 ${width} ${height}" role="img" aria-label="Page in your handwriting">`;
  if (guides) {
    svg += `<g data-guides="${grid ? 'grid' : 'lines'}" fill="none" stroke="#e1e8ed" stroke-width="0.16" aria-hidden="true">`;
    if (grid) {
      const right = grid.x + Math.floor((width - grid.x) / grid.cell + 1e-8) * grid.cell;
      const bottom = grid.y + Math.floor((height - grid.y) / grid.cell + 1e-8) * grid.cell;
      for (let y = grid.y; y <= bottom + 1e-7; y += grid.cell) {
        svg += `<path d="M ${mm(grid.x)},${mm(y)} H ${mm(right)}"/>`;
      }
      for (let x = grid.x; x <= right + 1e-7; x += grid.cell) {
        svg += `<path d="M ${mm(x)},${mm(grid.y)} V ${mm(bottom)}"/>`;
      }
    } else {
      for (let y = firstLine + 1.1; y < height - margin; y += step) {
        svg += `<path d="M ${margin},${mm(y)} H ${width - margin}"/>`;
      }
    }
    svg += '</g>';
  }
  svg += '<g fill="none" stroke="#173753" stroke-width="0.28" stroke-linecap="round" stroke-linejoin="round">';
  for (const { g, x, y } of pages[page]) {
    if (!g) {
      if (guides) svg += `<rect x="${mm(x)}" y="${mm(y - 2.3 * scale)}" width="${mm(1.45 * scale)}" height="${mm(2.3 * scale)}" stroke="#9b6125" stroke-dasharray=".5 .4"/>`;
      continue;
    }
    for (const path of lines ? g.l : g.c) {
      const d = path.map(([command, ...pts]) => command + ' ' + pts.reduce((coordinates, value, i) => {
        if (i % 2 === 0) coordinates.push(`${mm(x + value * scale)},${mm(y + pts[i + 1] * scale)}`);
        return coordinates;
      }, []).join(' ')).join(' ');
      svg += `<path d="${d}"/>`;
    }
  }
  return svg + '</g></svg>';
}

function showPage() {
  const total = layout.pages.length;
  visiblePage = Math.min(visiblePage, total - 1);
  controls.sheet.innerHTML = drawing(layout, visiblePage, { guides: true });
  controls['page-number'].textContent = `${visiblePage + 1} / ${total}`;
  controls.previous.disabled = visiblePage === 0;
  controls.next.disabled = visiblePage === total - 1;
  controls.download.disabled = !layout.pages[visiblePage].some(({ g }) => g) || layout.missing.size > 0 || !!layout.inputError;
  controls['download-label'].textContent = total > 1 ? `Download page ${visiblePage + 1}` : 'Download SVG';
}

function refresh() {
  pendingFrame = 0;
  const text = controls.text.value;
  const size = Number(controls.size.value);
  const paper = controls.paper.value;
  const dimensions = paperSizes[paper];
  const auto = controls.fit.checked;
  const gridded = controls['grid-mode'].checked;
  const desired = controls.target.valueAsNumber;
  const targetValid = Number.isSafeInteger(desired) && desired > 0;
  const target = auto && targetValid ? desired : 0;
  const cell = controls['grid-cell'].valueAsNumber;
  const x = controls['grid-x'].valueAsNumber;
  const y = controls['grid-y'].valueAsNumber;
  const gridValid = cell >= 1 && cell <= 20 && x >= 0 && x <= dimensions[0] - margin - 20 &&
    y >= 0 && y <= dimensions[1] - margin - 15;
  const grid = gridded && gridValid ? { cell, x, y } : undefined;
  const preferred = grid ? Math.min(230, Math.max(70, 5 * Math.round(size * cell / 25))) : size;
  layout = fitToPages(text, dimensions, preferred, controls.variant.value, grid, target);
  layout.inputError = auto && !targetValid ? 'Enter a whole number of pages greater than zero.'
    : gridded && !gridValid ? 'Enter a grid square from 1 to 20 mm and an intersection inside the writing area.' : '';
  controls['fit-options'].hidden = !auto;
  controls['grid-options'].hidden = !gridded;
  controls['size-label'].textContent = grid ? 'Size relative to grid' : auto ? 'Preferred size' : 'Letter size';
  const count = Array.from(text.normalize('NFC')).length;
  controls.chars.textContent = `${count} ${count === 1 ? 'character' : 'characters'}`;
  controls.clear.disabled = count === 0;
  controls.warning.hidden = layout.missing.size === 0;
  controls.warning.textContent = layout.missing.size
    ? `Missing paths for ${Array.from(layout.missing, c => `«${c}»`).join(', ')}. Edit these characters before downloading.` : '';
  controls['size-value'].value = `${size} %`;
  const formatMM = value => new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }).format(value);
  const gridLabel = grid ? ` · Grid squares ${formatMM(cell)} mm` : '';
  controls['paper-dimensions'].textContent = `${paper} · ${layout.width} × ${layout.height} mm${gridLabel}`;
  const result = controls['fit-result'];
  result.hidden = !auto && !gridded;
  const didNotFit = target && layout.rowCount && layout.pages.length !== target;
  result.dataset.kind = layout.inputError || didNotFit ? 'warning' : 'info';
  if (layout.inputError) {
    result.textContent = layout.inputError;
  } else if (auto && !layout.rowCount) {
    result.textContent = 'Enter text to calculate the layout.';
  } else if (didNotFit) {
    result.textContent = `The closest fit uses ${layout.pages.length} ${layout.pages.length === 1 ? 'page' : 'pages'}. Target: ${target}.`;
  } else if (auto) {
    result.textContent = `${target} ${target === 1 ? 'page' : 'pages'} · Letter size ${Math.round(layout.scale * 100)} % · ${formatMM(layout.paragraphGap)} mm extra between paragraphs`;
  } else if (grid) {
    result.textContent = `Grid squares ${formatMM(grid.cell)} mm · Letter size ${Math.round(layout.scale * 100)} % of the base size.`;
  } else {
    result.textContent = '';
  }
  controls['export-status'].textContent = '';
  showPage();
}

function requestRefresh() {
  if (!pendingFrame) pendingFrame = requestAnimationFrame(refresh);
}

function changePage(delta) {
  if (pendingFrame) {
    cancelAnimationFrame(pendingFrame);
    refresh();
  }
  visiblePage = Math.min(Math.max(0, visiblePage + delta), layout.pages.length - 1);
  showPage();
  controls.canvas.scrollTop = 0;
  controls['export-status'].textContent = '';
}

function adjustZoom() {
  const zoom = Number(controls.zoom.value);
  controls.sheet.style.setProperty('--sheet-width', `min(${zoom * 100}%,${zoom * 575}px)`);
  if (zoom === 1) controls.canvas.scrollLeft = 0;
}

controls.text.value = example;
controls.text.addEventListener('input', requestRefresh);
controls.variant.addEventListener('change', requestRefresh);
controls.size.addEventListener('input', requestRefresh);
for (const id of ['fit', 'target', 'grid-mode', 'grid-cell', 'grid-x', 'grid-y']) controls[id].addEventListener('input', requestRefresh);
controls.paper.addEventListener('change', () => {
  visiblePage = 0;
  controls.canvas.scrollTop = 0;
  requestRefresh();
});
controls.example.addEventListener('click', () => {
  controls.text.value = example;
  visiblePage = 0;
  controls.canvas.scrollTop = 0;
  controls.text.focus();
  controls.text.select();
  requestRefresh();
});
controls.clear.addEventListener('click', () => {
  controls.text.value = '';
  visiblePage = 0;
  controls.canvas.scrollTop = 0;
  controls.text.focus();
  requestRefresh();
});
controls.zoom.addEventListener('change', adjustZoom);
controls.previous.addEventListener('click', () => changePage(-1));
controls.next.addEventListener('click', () => changePage(1));
controls.download.addEventListener('click', () => {
  if (pendingFrame) {
    cancelAnimationFrame(pendingFrame);
    refresh();
  }
  if (controls.download.disabled) return;
  const blob = new Blob([drawing(layout, visiblePage, { lines: controls.linear.checked })], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = layout.pages.length === 1 ? 'handwriting.svg' : `handwriting-page-${visiblePage + 1}.svg`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  controls['export-status'].textContent = 'Download started';
});
adjustZoom();
refresh();
