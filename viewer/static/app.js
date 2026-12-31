"use strict";
const $ = id => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const TICKETS = ["taxi", "bus", "underground", "black"];
const TICKET_NAMES = ["Taxi", "Bus", "Metro", "Black", "Double move"];
const OFFICER_COLOURS = ["#2467c9", "#c8431f", "#3b7d23", "#7a45b8", "#0e7c93"];
const BOT_NAMES = { random: "Random", chaser: "Chaser", net: "Net", blocker: "Blocker",
                    runner: "Runner", ghost: "Ghost", "search-light": "Search, light",
                    "search-medium": "Search, medium", "search-heavy": "Search, heavy", learned: "Trained", "learned-2": "Trained, newest" };
const YOU = "you";
BOT_NAMES[YOU] = "You";
const SAVED = "saved-games";

let board, spots, game = null, frame = null, playing = false, movedAt = 0;
let task = Promise.resolve();   // changes to the shown frame happen one at a time

// --- helpers -------------------------------------------------------------

function draw(kind, attributes, parent, text) {
  const e = document.createElementNS(SVG, kind);
  for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.append(e);
  return e;
}

function make(kind, className, text, parent) {
  const e = document.createElement(kind);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  if (parent) parent.append(e);
  return e;
}

async function ask(path, body) {
  let reply;
  try {
    reply = await fetch(path, body && { method: "POST", body: JSON.stringify(body),
                                        headers: { "Content-Type": "application/json" } });
  } catch {
    throw new Error("The viewer has stopped. Start it again with python -m viewer, then reload this page.");
  }
  const value = await reply.json();
  if (!reply.ok) throw new Error(value.error);
  return value;
}

const spoken = ticket => TICKET_NAMES[ticket].toLowerCase();
const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;
const percent = x => `${(100 * x).toFixed(1)}%`;
const playerName = p => p === 0 ? "Mr. X" : `Officer ${p}`;

// --- map -----------------------------------------------------------------

/* For the classic map. Bend a line just enough to stay clear of stations it does not serve. */
function curve(a, b, kind) {
  const [ax, ay] = spots[a], [bx, by] = spots[b];
  if (kind === "taxi") return `M${ax} ${ay}L${bx} ${by}`;
  const dx = bx - ax, dy = by - ay;
  const side = kind === "underground" ? -1 : 1;
  let best = null;
  for (let i = 0; i <= 12; i++) for (const sign of i ? [side, -side] : [side]) {
    const bend = sign * (0.04 + i * 0.04);
    const cx = (ax + bx) / 2 - dy * bend * 2, cy = (ay + by) / 2 + dx * bend * 2;
    let crowding = 0;
    for (let k = 1; k < 24; k++) {
      const t = k / 24, u = 1 - t;
      const x = u * u * ax + 2 * u * t * cx + t * t * bx, y = u * u * ay + 2 * u * t * cy + t * t * by;
      if (x < 15 || y < 15 || x > 1600 - 15 || y > 1200 - 15) crowding += 60;
      for (const s in spots) if (s != a && s != b) {
        const gap = Math.hypot(x - spots[s][0], y - spots[s][1]);
        if (gap < 30) crowding += 30 - gap;
      }
    }
    const cost = crowding + 260 * Math.abs(bend);
    if (!best || cost < best.cost) best = { cost, d: `M${ax} ${ay}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${bx} ${by}` };
  }
  return best.d;
}

function drawChennai(map, lines) {
  const [x, y, width, height] = board.view;
  draw("image", { href: "map.webp", x, y, width, height }, map);
  map.append(lines);
  for (const kind of ["taxi", "boat", "bus", "underground"]) for (const r of board.routes) if (r.kind === kind) {
    const d = "M" + r.points.map(p => p.join(" ")).join("L"), ends = { d, "data-a": r.a, "data-b": r.b, "data-kind": kind };
    if (!r.street && kind !== "boat") draw("path", { class: `link casing ${kind}-casing`, ...ends }, lines);
    draw("path", { class: `link ${kind}`, ...ends }, lines);
  }
}

/* The plain map the game had first. The stations are in the same places. */
function drawClassic(map, lines) {
  for (const [x, y, w, h, turn] of [[330, 420, 210, 130, -8], [1120, 300, 170, 120, 12], [640, 960, 190, 100, -5], [1290, 900, 150, 150, 6], [700, 130, 200, 90, 4]])
    draw("rect", { class: "park", x, y, width: w, height: h, rx: 34, transform: `rotate(${turn} ${x + w / 2} ${y + h / 2})` }, map);
  draw("path", { class: "water", d: "M-420 1180C100 1170 300 1100 440 1077S840 1000 926 875 850 690 917 601 1190 570 1328 628 1560 690 2020 610" }, map);
  map.append(lines);
  for (const r of board.routes) if (r.kind === "taxi") draw("path", { class: "link street", d: curve(r.a, r.b, "taxi") }, lines);
  for (const kind of ["taxi", "underground", "bus", "boat"]) for (const r of board.routes) if (r.kind === kind)
    draw("path", { class: `link ${kind}`, d: curve(r.a, r.b, kind), "data-a": r.a, "data-b": r.b, "data-kind": kind }, lines);
}

function drawMap() {
  const map = $("map"), classic = $("map-style").value === "classic";
  document.body.dataset.map = $("map-style").value;
  map.replaceChildren();
  map.setAttribute("viewBox", classic ? "38 55 1498 1117" : board.view.join(" "));
  const defs = draw("defs", {}, map);
  const glow = draw("radialGradient", { id: "glow" }, defs);
  draw("stop", { offset: ".45", "stop-color": "#000" }, glow);
  draw("stop", { offset: "1", "stop-color": "#000", "stop-opacity": "0" }, glow);
  const mask = draw("mask", { id: "clearings", maskUnits: "userSpaceOnUse", x: -400, y: -400, width: 2400, height: 2000 }, defs);
  draw("rect", { x: -400, y: -400, width: 2400, height: 2000, fill: "#fff" }, mask);
  draw("g", { id: "clear-spots" }, mask);

  const lines = draw("g", { id: "lines" }, map);
  (classic ? drawClassic : drawChennai)(map, lines);

  draw("rect", { id: "fog-layer", x: -400, y: -400, width: 2400, height: 2000, mask: "url(#clearings)" }, map);
  if (!classic) for (const [words, x, y, w, h] of board.names) {
    const g = draw("g", { class: "place" }, map);
    draw("rect", { x: x - w / 2, y: y - h / 2, width: w, height: h, rx: 9 }, g);
    words.forEach((word, i) => draw("text", { x, y: y + 5 + (i - (words.length - 1) / 2) * 18 }, g, word));
  }
  draw("path", { class: "trail", id: "trail" }, map);
  const stations = draw("g", {}, map);
  draw("g", { id: "lamps" }, map);
  for (const [s, x, y] of board.stations) {
    const g = draw("g", { class: "station", id: `s${s}`, transform: `translate(${x} ${y})` }, stations);
    const serves = kind => board.routes.some(r => r.kind === kind && (r.a === s || r.b === s));
    const bus = serves("bus"), metro = serves("underground");
    draw("rect", { x: -20, y: -16, width: 40, height: 32, rx: 8 }, g);
    // Classic marks the metro with a second bar. Chennai prints its number in red.
    if (bus) draw("rect", { class: "bus-bar", x: -13, y: 7.6, width: classic && metro ? 12 : 26, height: 4.8, rx: 1.5 }, g);
    if (classic && metro) draw("rect", { class: "metro-bar", x: 1, y: 7.6, width: 12, height: 4.8, rx: 1.5 }, g);
    draw("text", { y: bus ? 4 : 6, class: metro && !classic ? "metro" : "" }, g, s);
    g.addEventListener("pointerenter", () => focusStation(s));
    g.addEventListener("pointerleave", () => focusStation(null));
    g.addEventListener("click", () => chooseStation(s));
  }
  draw("rect", { class: "last-seen", id: "last-seen", x: -29, y: -24, width: 58, height: 48, rx: 12, visibility: "hidden" }, map);
  const pieces = draw("g", { id: "pieces" }, map);
  for (let p = 0; p < 6; p++) {
    const g = draw("g", { class: "piece", id: `p${p}`, visibility: "hidden" }, pieces);
    if (p === 0) {
      draw("path", { class: "halo", d: "M0-37 37 0 0 37-37 0Z", style: "stroke-width:3.5;stroke:var(--ink)" }, g);
      draw("path", { d: "M0-29 29 0 0 29-29 0Z", fill: "#172a3a" }, g);
      draw("path", { d: "m-9-9 18 18m0-18-18 18", style: "stroke:#ffd46b;stroke-width:5" }, g);
    } else {
      draw("circle", { class: "halo", r: 29, style: "stroke:var(--ink)" }, g);
      draw("circle", { r: 22, fill: OFFICER_COLOURS[p - 1] }, g);
      draw("text", { y: 7 }, g, p);
    }
  }
}

function focusStation(s) {
  $("lines").classList.toggle("focus", s !== null);
  document.querySelectorAll(".near").forEach(e => e.classList.remove("near"));
  $("station-info").hidden = s === null;
  if (s === null) return;
  const next = {};
  for (const line of document.querySelectorAll("#lines [data-a]")) {
    const a = +line.dataset.a, b = +line.dataset.b;
    if (a !== s && b !== s) continue;
    const other = a === s ? b : a, kind = line.dataset.kind;
    line.classList.add("near");
    if (line.classList.contains("casing")) continue;
    $(`s${other}`).classList.add("near");
    (next[kind] ??= []).push(other);
  }
  const info = $("station-info");
  info.replaceChildren(make("b", "", `Station ${s}`));
  for (const kind of ["taxi", "bus", "underground", "boat"]) if (next[kind])
    make("div", "", `${{ taxi: "Taxi", bus: "Bus", underground: "Metro", boat: "Boat" }[kind]} to ${next[kind].sort((a, b) => a - b).join(", ")}`, info);
}

// --- learning from the trained Mr. X --------------------------------------

const ticketName = t => TICKET_NAMES[t];
const moveName = o => `${ticketName(o.ticket)} to ${o.station}${o.double ? ", then move again" : ""}`;

function showWhy(f) {
  $("why").hidden = f.secret;   // it would give Mr. X away while you hunt him
  const why = f.why;
  $("why-body").hidden = !why;
  $("why-empty").hidden = !!why;
  if (!why) {
    $("why-empty").textContent = f.index === 0 ? "Mr. X has not moved yet."
      : f.positions[0] ? "This needs PyTorch. See the README to install it."
      : "Hidden with Mr. X, so you can guess first. Tick Show Mr. X to see his reasons.";
    return;
  }
  const own = game.fugitive.startsWith("learned");
  $("why-title").textContent = own ? "Why this move?" : "What the trained Mr. X would do";
  $("why-chance").replaceChildren(make("b", "", percent0(why.chance)),
    ` chance of escaping ${own ? "" : "if he took over "}in round ${why.round}`);
  drawChances(why.chances, why.round);
  showOptions($("options"), why.options, 0);
}

/* The trained player's favourite moves, with the facts a player can check on the map. */
function showOptions(list, options, player) {
  list.replaceChildren(...options.map(o => {
    const li = make("li"), move = make("div", "move", undefined, li);
    make("span", `swatch t${o.ticket}`, undefined, move);
    make("b", "", moveName(o), move);
    if (o.played) make("span", "played", "Played", move);
    make("span", "", percent0(o.share), move).title = "How strongly he prefers this move";
    make("div", "share", undefined, li).style.width = percent(o.share);
    make("div", "facts", player
      ? `Chance he is there: ${percent0(o.there)}. There or one move away: ${percent0(o.reach)}.`
      : `Nearest officer ${plural(o.nearest, "move")} away. Police must consider ${plural(o.places, "place")}. ${plural(o.waysOn, "way")} on.`, li);
    li.onpointerenter = () => $(`s${o.station}`).classList.add("near");
    li.onpointerleave = () => $(`s${o.station}`).classList.remove("near");
    return li;
  }));
}

const percent0 = x => x > 0.99 ? "over 99%" : x < 0.01 ? "under 1%" : `${Math.round(100 * x)}%`;

// --- your moves ----------------------------------------------------------

let chosen = null;
const optionName = c => c.station === null ? "Pass" : `${ticketName(c.ticket)}${c.double ? ", then move again" : ""}`;

function showYourMove(f) {
  chosen = null;
  $("hint-options").replaceChildren();
  $("your-move").hidden = !f.yourTurn;
  $("undo").hidden = !lastOwnMove(f);
  $("coach").hidden = !f.coach?.options.length || f.coach.player === 0;  // Mr. X has his own panel
  if (f.coach) {
    const played = f.coach.options.findIndex(o => o.played);
    $("coach-title").textContent = played === 0 ? "The trained player agrees with your last move"
      : `What the trained ${f.coach.player ? "officer" : "Mr. X"} preferred last time`;
    showOptions($("coach-options"), f.coach.options, f.coach.player);
  }
  showChoices(f);
}

function showChoices(f) {
  document.querySelectorAll(".choice").forEach(e => e.classList.remove("choice", "chosen"));
  if (!f.yourTurn) return;
  const stations = [...new Set(f.choices.map(c => c.station))].filter(s => s !== null).sort((a, b) => a - b);
  for (const s of stations) $(`s${s}`).classList.add("choice");
  if (chosen) $(`s${chosen}`).classList.add("chosen");
  $("your-title").textContent = f.turn ? `Your move, officer ${f.turn}` : "Your move, Mr. X";
  $("your-help").textContent = !stations.length ? "This officer cannot move."
    : chosen ? `How will you get to ${chosen}?` : "Choose a marked station on the map, or from this list.";
  const box = $("your-options");
  box.replaceChildren();
  if (stations.length && !chosen) {
    for (const s of stations) make("button", "", s, box).onclick = () => chooseStation(s);
    return;
  }
  for (const c of f.choices.filter(c => c.station === chosen)) {
    const b = make("button", "wide", undefined, box);
    if (c.ticket !== null) make("span", `swatch t${c.ticket}`, undefined, b);
    make("span", "", optionName(c), b);
    b.onclick = () => playMove(c.action);
  }
  if (chosen) make("button", "wide", "Choose another station", box).onclick = () => { chosen = null; showChoices(f); };
}

function chooseStation(s) {
  if (!frame?.yourTurn) return;
  const ways = frame.choices.filter(c => c.station === s);
  if (!ways.length) return;
  if (ways.length === 1) return playMove(ways[0].action);
  chosen = s;
  showChoices(frame);
}

async function playMove(action) {
  const current = game, index = frame.index;
  $("your-move").hidden = true;
  try {
    await ask(`api/games/${current.id}/moves`, { index, action });
    if (current !== game) return;
    playing = true;
    await go(() => index + 1);
  } catch (error) { problem(error); }
}

async function showHint() {
  try {
    const { options, player } = await ask(`api/games/${game.id}/hints/${frame.index}`);
    showOptions($("hint-options"), options, player);
    if (!options.length) make("li", "", "Hints need PyTorch. See the README to install it.", $("hint-options"));
  } catch (error) { problem(error); }
}

const lastOwnMove = f => f.index > 0 && [game.fugitive, ...game.police].includes(YOU) && f.coach !== null;

/* Go back to the latest point where you had a choice. */
async function takeBack() {
  playing = false;
  let before;
  do {
    before = frame.index;
    await go(() => frame.index - 1);
  } while (frame.index < before && frame.index > 0 && !frame.yourTurn);
}

/* His chance of escaping before each move. Choosing a round jumps to it. */
function drawChances(chances, round) {
  const svg = $("chances"), x = r => 34 + (r - 1) * 10.6, y = c => 8 + 56 * (1 - c);
  svg.replaceChildren();
  for (const level of [0, 0.5, 1]) {
    draw("line", { class: "axis", x1: 34, x2: 280, y1: y(level), y2: y(level) }, svg);
    draw("text", { class: "tick", x: 29, y: y(level) + 4, "text-anchor": "end" }, svg, `${100 * level}%`);
  }
  for (const r of board.revealRounds) draw("text", { class: "tick", x: x(r), y: 80, "text-anchor": "middle" }, svg, r);
  draw("path", { class: "chance-line", d: "M" + chances.map(([r, c]) => `${x(r)} ${y(c)}`).join("L") }, svg);
  const now = chances.find(([r]) => r === round);
  draw("circle", { class: "chance-dot", cx: x(round), cy: y(now[1]), r: 5 }, svg);
  for (const [r, c, index] of chances) {
    const hit = draw("rect", { class: "hit", x: x(r) - 5.3, y: 4, width: 10.6, height: 64 }, svg);
    draw("title", {}, hit, `Round ${r}: ${percent0(c)}`);
    hit.addEventListener("click", () => { playing = false; showButtons(); go(() => index); });
  }
}

async function openHabits() {
  let h;
  try { h = (await ask("api/lessons")).habits; } catch (error) { return problem(error); }
  const body = $("habits-body");
  body.replaceChildren();
  $("habits-note").textContent = h
    ? `From ${h.games.toLocaleString()} games against search and trained police. He escaped ${percent0(h.escaped)} of them.`
    : "Nothing to show yet. Run python -m train.study first.";
  if (h) {
    make("h3", "", "Black tickets", body);
    make("p", "", `He plays one on ${percent0(h.blackAfterReveal)} of rounds straight after being seen, and on ${percent0(h.blackOnReveal)} of rounds when he is about to be seen. In all other rounds it is ${percent0(h.blackOtherwise)}.`, body);
    const svg = draw("svg", { viewBox: "0 0 660 150", role: "img", "aria-label": "Share of moves made with a black ticket, by round" }, body);
    const top = Math.max(0.2, Math.ceil(Math.max(...h.blackByRound) * 5) / 5), y = v => 12 + 108 * (1 - v / top);
    for (let v = 0; v <= top + 0.01; v += 0.2) {
      draw("line", { class: "axis", x1: 40, x2: 655, y1: y(v), y2: y(v) }, svg);
      draw("text", { class: "tick", x: 34, y: y(v) + 4, "text-anchor": "end" }, svg, `${Math.round(100 * v)}%`);
    }
    h.blackByRound.forEach((v, i) => {
      const left = 44 + i * 25.5, height = y(0) - y(v), curve = Math.min(4, height);
      draw("path", { class: "bar", d: `M${left} ${y(0)}V${y(v) + curve}q0 ${-curve} ${curve} ${-curve}h${17 - 2 * curve}q${curve} 0 ${curve} ${curve}V${y(0)}Z` }, svg);
      draw("text", { class: "tick", x: left + 8.5, y: 135, "text-anchor": "middle" }, svg, i + 1);
      draw("title", {}, draw("rect", { class: "hit", x: left - 4, y: 8, width: 25.5, height: 114 }, svg), `Round ${i + 1}: ${percent(v)}`);
    });
    make("p", "where", `Share of his moves made with a black ticket, by round. He is seen in rounds ${board.revealRounds.join(", ")}.`, body);
    make("h3", "", "Double moves", body);
    make("p", "", `He saves them for danger. He starts one on ${percent0(h.doubleWhenClose)} of his moves when an officer is next to him, ${percent0(h.doubleWhenNear)} when the nearest is two moves away, and ${percent0(h.doubleWhenFar)} when they are farther off.`, body);
    make("h3", "", "Stations he visits most", body);
    make("p", "", "Choose one to find it on the map.", body);
    const list = make("div", "station-links", undefined, body);
    for (const { station, visits } of h.stations) {
      const b = make("button", "", station, list);
      b.title = plural(visits, "visit");
      b.onclick = () => { $("habits").close(); focusStation(station); };
    }
  }
  $("habits").showModal();
}

async function showEscapes() {
  const { escapes } = await ask("api/lessons");
  $("escapes").hidden = !escapes?.length;
  for (const e of escapes ?? []) {
    const li = make("li", "", undefined, $("escape-list"));
    make("span", "", `${BOT_NAMES[e.police[0]]} police, round ${e.round}`, li);
    make("button", "", "Watch", li).onclick = () => startGame({ police: e.police, fugitive: e.fugitive, seed: e.seed });
  }
}

// --- showing a frame -----------------------------------------------------

function describe(f) {
  const m = f.move;
  if (f.over) {
    const catcher = f.positions.indexOf(f.positions[0], 1);
    return {
      captured: ["The police win", `Officer ${catcher} caught Mr. X at station ${f.positions[0]} in round ${f.round}.`],
      trapped: ["The police win", `Mr. X was boxed in at station ${f.positions[0]} after round ${f.round}.`],
      survived: ["Mr. X escapes", "Mr. X survived all 24 rounds."],
      "police stuck": ["Mr. X escapes", `No officer had a usable ticket left in round ${f.round}.`],
    }[f.ending];
  }
  const places = `Mr. X could be at ${plural(f.possible.length, "place")}.`;
  if (!m) return ["Everyone is in position", places];
  if (m.pass) return [`${playerName(m.player)} cannot move`, places];
  const ticket = spoken(m.ticket);
  if (m.player === 0) {
    const seen = f.log[f.round - 1].seen;
    const route = m.to ? `Mr. X: ${m.from} to ${m.to}` : seen ? `Mr. X surfaces at ${seen}` : "Mr. X moves unseen";
    return [route, `Round ${f.round}, ${ticket} ticket${m.double ? ", first half of a double move" : ""}. ${places}`];
  }
  return [`Officer ${m.player}: ${m.from} to ${m.to}`, `Round ${f.round}, by ${ticket}. ${places}`];
}

function showRounds(f) {
  const items = [];
  for (let r = 1; r <= 24; r++) {
    const entry = f?.log[r - 1], li = make("li", "", r);
    if (board.revealRounds.includes(r)) li.classList.add("reveal");
    if (entry) {
      li.classList.add("used", TICKETS[entry.ticket]);
      li.classList.toggle("double", entry.double);
      make("b", "", entry.seen ? `at ${entry.seen}` : TICKET_NAMES[entry.ticket], li);
      li.title = `Round ${r}: ${spoken(entry.ticket)} ticket${entry.double ? ", first half of a double move" : ""}`
        + (entry.seen ? `, seen at station ${entry.seen}` : "");
    } else if (board.revealRounds.includes(r)) {
      make("b", "", "Seen", li);
      li.title = `Mr. X must show himself in round ${r}`;
    }
    if (f && r === f.round) li.classList.add("current");
    items.push(li);
  }
  $("rounds").replaceChildren(...items);
}

function showPlayers(f) {
  const rows = [];
  for (let p = 0; p < 6; p++) {
    const row = make("div", "player");
    row.classList.toggle("turn", !f.over && f.turn === p);
    const badge = make("div", p ? "badge" : "badge x", p || "X", row);
    if (p) badge.style.background = OFFICER_COLOURS[p - 1];
    const who = make("div", "", BOT_NAMES[p ? game.police[p - 1] : game.fugitive], row);
    const at = f.positions[p];
    make("div", "where", at ? `Station ${at}` : f.lastSeen ? `Last seen at ${f.lastSeen[0]}` : "Not seen yet", who);
    const tickets = make("div", "tickets", undefined, row);
    (p ? f.tickets.police[p - 1] : f.tickets.fugitive).forEach((n, t) => {
      const chip = make("span", `t${t}`, t === 4 ? `${n}×2` : n, tickets);
      chip.title = `${TICKET_NAMES[t]}: ${n}`;
    });
    rows.push(row);
  }
  $("players").replaceChildren(...rows);
}

function showMap(f) {
  f.positions.forEach((s, p) => {
    const piece = $(`p${p}`);
    piece.setAttribute("visibility", s ? "visible" : "hidden");
    if (s) piece.style.transform = `translate(${spots[s][0]}px, ${spots[s][1]}px)`;
    piece.classList.toggle("turn", !f.over && f.turn === p);
  });
  const lamps = $("lamps"), clear = $("clear-spots");
  lamps.replaceChildren();
  clear.replaceChildren();
  const fog = $("fog").checked;
  $("fog-layer").classList.toggle("off", !fog);
  if (fog) for (const s of f.possible) {
    const [x, y] = spots[s];
    draw("circle", { cx: x, cy: y, r: 74, fill: "url(#glow)" }, clear);
    draw("rect", { class: "lamp", x: x - 25, y: y - 20, width: 50, height: 40, rx: 10 }, lamps);
  }
  $("trail").setAttribute("d", f.trail ? "M" + f.trail.map(s => spots[s].join(" ")).join("L") : "");
  const seen = $("last-seen"), hidden = !f.positions[0] && f.lastSeen;
  seen.setAttribute("visibility", hidden ? "visible" : "hidden");
  if (hidden) seen.setAttribute("transform", `translate(${spots[f.lastSeen[0]].join(" ")})`);
}

function render(f) {
  frame = f;
  document.documentElement.style.setProperty("--glide", `${Math.min(0.35, 0.6 * $("delay").value)}s`);
  const [headline, detail] = describe(f);
  $("headline").textContent = headline;
  $("detail").textContent = detail;
  $("detail").className = "";
  showRounds(f);
  showPlayers(f);
  showWhy(f);
  showYourMove(f);
  showMap(f);
  if (f.over) playing = false;
  showButtons();
}

function showButtons() {
  $("play").textContent = playing ? "Pause" : frame?.over ? "Replay" : "Play";
  $("back").disabled = !frame || frame.index === 0;
  $("step").disabled = !canAdvance();
  $("play").disabled = !game || (frame && !frame.over && !canAdvance());
  $("save").disabled = !game || [game.fugitive, ...game.police].includes(YOU);
  $("show").disabled = !!frame && (frame.secret || game.fugitive === YOU);
}

function problem(error) {
  playing = false;
  $("headline").textContent = "Something went wrong";
  $("detail").textContent = error.message;
  $("detail").className = "problem";
  showButtons();
}

// --- playing -------------------------------------------------------------

/* Queue a change of frame. `where` is worked out when its turn comes. */
function go(where) {
  task = task.then(async () => {
    const current = game, index = where();
    if (!current || index === null || index < 0) return;
    const f = await ask(`api/games/${current.id}/frames/${index}?show=${$("show").checked ? 1 : 0}`);
    if (current !== game) return;
    render(f);
    movedAt = performance.now();
  }).catch(problem);
  return task;
}

/* Your own turn waits for you, unless you are looking back at moves already made. */
const canAdvance = () => !!frame && !frame.over && (!frame.yourTurn || frame.recorded);
const forward = () => go(() => canAdvance() ? frame.index + 1 : null);

async function runClock() {
  for (;;) {
    if (playing && performance.now() - movedAt >= 1000 * $("delay").value)
      await go(() => playing && canAdvance() ? frame.index + 1 : null);
    await new Promise(done => setTimeout(done, playing && +$("delay").value < 0.05 ? 0 : 25));
  }
}

/* Start with you on one side, against the opponents chosen in the line-up. */
function playAs(side) {
  const set = (id, name) => { $(id).value = name; $(id).dispatchEvent(new Event("change")); };
  if (side === "fugitive") {
    if (readLineUp().police.includes(YOU)) set("everyone", "learned");
    set("fugitive", YOU);
  } else {
    if ($("fugitive").value === YOU) set("fugitive", "learned-2");
    set("everyone", YOU);
  }
  startGame(readLineUp());
}

async function startGame(lineUp) {
  try {
    const { id, seed } = await ask("api/games", lineUp);
    game = { ...lineUp, id, seed };
    frame = null;
    playing = true;
    await go(() => 0);
  } catch (error) { problem(error); }
}

function togglePlay() {
  if (!game) return;
  if (frame?.over) { playing = true; go(() => 0); }
  else if (canAdvance()) playing = !playing;
  showButtons();
}

function stepBy(change) {
  playing = false;
  showButtons();
  return change > 0 ? forward() : go(() => frame ? frame.index - 1 : null);
}

// --- side panel ----------------------------------------------------------

const readLineUp = () => ({ police: [1, 2, 3, 4, 5].map(p => $(`officer${p}`).value), fugitive: $("fugitive").value });

function fill(select, names) {
  for (const name of names) select.add(new Option(BOT_NAMES[name] ?? name, name));
}

function buildForm() {
  $("everyone").add(new Option("Mixed", ""));
  fill($("everyone"), [YOU]);
  fill($("everyone"), board.police);
  for (let p = 1; p <= 5; p++) {
    const label = make("label", "", `Officer ${p} `, $("officers"));
    const select = make("select", "", undefined, label);
    select.id = `officer${p}`;
    fill(select, [YOU, ...board.police]);
    select.value = "learned";
    select.onchange = () => {
      const chosen = readLineUp().police;
      $("everyone").value = chosen.every(c => c === chosen[0]) ? chosen[0] : "";
    };
  }
  fill($("fugitive"), [YOU, ...board.fugitive]);
  $("fugitive").value = "learned-2";
  $("everyone").value = "learned";
  $("everyone").onchange = e => {
    if (e.target.value) for (let p = 1; p <= 5; p++) $(`officer${p}`).value = e.target.value;
  };
}

/* Show progress until the simulation ends. Gives its report, or null if it was cancelled. */
async function watchJob(job) {
  const began = performance.now();
  $("cancel").disabled = false;
  $("cancel").onclick = () => { $("cancel").disabled = true; ask(`api/jobs/${job}/cancel`, {}).catch(problem); };
  try {
    for (;;) {
      const s = await ask(`api/jobs/${job}`);
      if (s.error) throw new Error(s.error);
      if (!s.running) return s.report;
      const waited = (performance.now() - began) / 1000, left = waited * (s.games - s.done) / s.done;
      $("running").hidden = waited < 0.3;   // quick runs finish before this would be readable
      $("progress").value = s.done / s.games;
      $("progress-text").textContent = !s.done ? "Starting"
        : `${s.done.toLocaleString()} played, ${left < 90 ? plural(Math.ceil(left), "second") : plural(Math.ceil(left / 60), "minute")} left`;
      await new Promise(done => setTimeout(done, 150));
    }
  } finally { $("running").hidden = true; }
}

async function openTournament() {
  let t;
  try { t = await ask("api/tournament"); } catch (error) { return problem(error); }
  const table = $("tournament-table"), rows = Object.entries(t.results);
  table.replaceChildren();
  $("tournament-note").textContent = rows.length && t.missing
    ? `${plural(t.missing, "pairing")} still to play. Choose a square to load that line-up.`
    : rows.length ? `Toughest police: ${BOT_NAMES[t.toughest[0]]}, judged by their worst match-up. Choose a square to load that line-up.`
    : "No results yet. Run python -m sim --tournament to play every pairing.";
  if (rows.length) {
    const fugitives = board.fugitive.filter(f => rows.some(([, row]) => row[f]));
    const head = make("tr", "", undefined, make("thead", "", undefined, table));
    make("th", "", "Police", head);
    for (const f of fugitives) make("th", "", BOT_NAMES[f], head);
    const body = make("tbody", "", undefined, table);
    for (const [p, row] of rows) {
      const tr = make("tr", "", undefined, body);
      make("th", "", BOT_NAMES[p], tr);
      for (const f of fugitives) {
        const cell = make("td", "", undefined, tr), r = row[f];
        if (!r) continue;
        const rate = r.police / r.games, button = make("button", "", `${Math.round(100 * rate)}%`, cell);
        button.style.background = `color-mix(in srgb, #2f62ad ${Math.round(100 * rate)}%, #fff)`;
        button.style.color = rate > 0.55 ? "#fff" : "var(--ink)";
        button.title = `${BOT_NAMES[p]} against ${BOT_NAMES[f]}: police won ${r.police.toLocaleString()} of ${plural(r.games, "game")}`;
        button.classList.toggle("toughest", p === t.toughest?.[0] && f === t.toughest[1]);
        button.onclick = () => {
          $("everyone").value = p;
          $("everyone").dispatchEvent(new Event("change"));
          $("fugitive").value = f;
          $("tournament").close();
        };
      }
    }
  }
  $("tournament").showModal();
}

async function runMany() {
  const lineUp = readLineUp(), out = $("result");
  if ([lineUp.fugitive, ...lineUp.police].includes(YOU)) {
    out.replaceChildren(make("p", "problem", "Choose a strategy in place of You to play many games."));
    return;
  }
  $("simulate").disabled = true;
  out.replaceChildren();
  try {
    const { job } = await ask("api/simulate", { ...lineUp, games: +$("games").value });
    const r = await watchJob(job);
    if (!r) {
      out.replaceChildren(make("p", "", "Cancelled."));
      $("simulate").disabled = false;
      return;
    }
    const bar = make("div", "split");
    for (const side of ["police", "fugitive"]) make("div", side, undefined, bar).style.width = percent(r[side].wins / r.games);
    const line = (name, s) => make("p", "", `${name} won ${percent(s.wins / r.games)} (likely ${percent(s.low)} to ${percent(s.high)})`);
    const endings = Object.entries(r.endings).filter(([, n]) => n).map(([k, n]) => `${k} ${n.toLocaleString()}`).join(", ");
    out.replaceChildren(bar, line("Police", r.police), line("Mr. X", r.fugitive),
      make("p", "", `How they ended: ${endings}.`));
    if (r.averageCaptureRound) make("p", "", `Police wins came in round ${r.averageCaptureRound.toFixed(1)} on average.`, out);
    for (const [side, text] of [["fugitive", "Watch an escape"], ["police", "Watch a police win"]])
      if (r[side].example !== null) make("button", "", text, out).onclick = () => startGame({ ...lineUp, seed: r[side].example });
  } catch (error) { out.replaceChildren(make("p", "problem", error.message)); }
  $("simulate").disabled = false;
}

const readSaved = () => { try { return JSON.parse(localStorage.getItem(SAVED)) ?? []; } catch { return []; } };

function showSaved() {
  const saved = readSaved(), list = $("saved-list");
  list.replaceChildren();
  if (!saved.length) make("li", "where", "Save a game to replay it later.", list);
  saved.forEach((s, i) => {
    const li = make("li", "", undefined, list), teams = [...new Set(s.police)].map(n => BOT_NAMES[n]).join(", ");
    make("span", "", `${BOT_NAMES[s.fugitive]} against ${teams}, game ${s.seed}`, li);
    make("button", "", "Watch", li).onclick = () => startGame({ police: s.police, fugitive: s.fugitive, seed: s.seed });
    make("button", "", "Remove", li).onclick = () => { saved.splice(i, 1); localStorage.setItem(SAVED, JSON.stringify(saved)); showSaved(); };
  });
}

function saveGame() {
  const saved = readSaved(), { police, fugitive, seed } = game;
  const same = s => JSON.stringify([s.police, s.fugitive, s.seed]) === JSON.stringify([police, fugitive, seed]);
  if (!saved.some(same)) saved.unshift({ police, fugitive, seed });
  localStorage.setItem(SAVED, JSON.stringify(saved));
  showSaved();
}

// --- start ---------------------------------------------------------------

function setUpMapChoice() {
  const saved = localStorage.getItem("map-style");
  if (saved === "classic" || saved === "chennai") $("map-style").value = saved;
  $("map-style").onchange = () => {
    localStorage.setItem("map-style", $("map-style").value);
    drawMap();
    if (frame) { showMap(frame); showChoices(frame); }
  };
}

async function main() {
  board = await ask("api/board");
  spots = Object.fromEntries(board.stations.map(([s, x, y]) => [s, [x, y]]));
  setUpMapChoice();
  drawMap();
  buildForm();
  showRounds(null);
  showSaved();
  showButtons();
  $("line-up").onsubmit = e => { e.preventDefault(); startGame(readLineUp()); };
  $("play").onclick = togglePlay;
  $("play-x").onclick = () => playAs("fugitive");
  $("play-police").onclick = () => playAs("police");
  $("hint").onclick = showHint;
  $("undo").onclick = takeBack;
  $("back").onclick = () => stepBy(-1);
  $("step").onclick = () => stepBy(1);
  $("delay").oninput = () => { $("delay-text").textContent = `${(+$("delay").value).toFixed(1)} s`; };
  $("show").onchange = () => go(() => frame ? frame.index : null);
  $("fog").onchange = () => frame && showMap(frame);
  $("simulate").onclick = runMany;
  $("save").onclick = saveGame;
  $("open-habits").onclick = openHabits;
  $("close-habits").onclick = () => $("habits").close();
  $("open-tournament").onclick = openTournament;
  $("close-tournament").onclick = () => $("tournament").close();
  document.addEventListener("keydown", e => {
    if (e.target.closest("input, select, button, dialog")) return;
    if (e.key === " ") { e.preventDefault(); togglePlay(); }
    if (e.key === "ArrowLeft") stepBy(-1);
    if (e.key === "ArrowRight") stepBy(1);
  });
  runClock();
  showEscapes().catch(problem);
  await startGame(readLineUp());
}
main().catch(problem);
