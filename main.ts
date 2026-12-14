// Top-10 word frequency, fastest: scan the file once as bytes and count
// without ever building a string per word occurrence.
//
// Words of up to 16 letters are encoded exactly as base-32 digits (a=1..z=26):
// the first 10 letters in a Float64 (32^10 = 2^50, exact), letters 11-16 in
// an Int32. Digit values are 1..26, never 0, so the encoding also fixes the
// word length (a stored length byte is kept anyway for decoding/comparing).
// Those words live in a custom open-addressing table over typed arrays:
// one probe, integer compares, no allocation, no string hashing.
//
// Longer words (rare, except the long-word test) go to a second table keyed
// by a rolling hash plus start/length into the file buffer, and every hash
// hit is verified byte for byte, so hash collisions can never merge words.
//
// Selection is two passes over the tables: first the 10th-highest count T,
// then every word above T plus the lexicographically smallest words at T
// (at most 10 kept, compared digit/byte-wise, never decoded). Only the
// final <=10 winners are decoded to strings for output.

import { readFileSync, writeFileSync, readdirSync } from 'node:fs';

const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';

let inName = '';
for (const name of readdirSync(inDir)) {
  if (name.endsWith('.in')) { inName = name; break; }
}
const buf = readFileSync(inDir + '/' + inName);
const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.length);
const n = bytes.length;

// ---- short-word table (len <= 16), sized from the file, grows at 70% ----
let cap = 1024;
while (cap < 131072 && cap * 10 < n) cap <<= 1;
let mask = cap - 1;
let shift = 32 - Math.log2(cap); // slot = top bits of the mixed hash
let growAt = (cap * 7) / 10;
let keys = new Float64Array(cap);   // letters 1-10, base 32
let keys2 = new Int32Array(cap);    // letters 11-16, base 32 (0 if none)
let lens = new Uint8Array(cap);     // word length 1..16
let counts = new Int32Array(cap);   // 0 = empty slot
let distinct = 0;

function growShort() {
  const oldKeys = keys, oldKeys2 = keys2, oldLens = lens, oldCounts = counts;
  cap <<= 1; mask = cap - 1; shift--; growAt = (cap * 7) / 10;
  keys = new Float64Array(cap);
  keys2 = new Int32Array(cap);
  lens = new Uint8Array(cap);
  counts = new Int32Array(cap);
  for (let i = 0; i < oldCounts.length; i++) {
    const c = oldCounts[i];
    if (c === 0) continue;
    const code = oldKeys[i], code2 = oldKeys2[i];
    let h = Math.imul(code | 0, 2654435761);
    if (code2 !== 0) h ^= Math.imul(code2, 2246822519);
    let idx = h >>> shift;
    while (counts[idx] !== 0) idx = (idx + 1) & mask;
    keys[idx] = code; keys2[idx] = code2; lens[idx] = oldLens[i]; counts[idx] = c;
  }
}

// ---- long-word table (len > 16): rolling hash + slice into the buffer ----
let lCap = 1024, lMask = lCap - 1, lShift = 22, lGrowAt = 716;
let lHash = new Int32Array(lCap);
let lStart = new Int32Array(lCap);
let lLen = new Int32Array(lCap);
let lCounts = new Int32Array(lCap);
let lDistinct = 0;

function growLong() {
  const oH = lHash, oS = lStart, oL = lLen, oC = lCounts;
  lCap <<= 1; lMask = lCap - 1; lShift--; lGrowAt = (lCap * 7) / 10;
  lHash = new Int32Array(lCap);
  lStart = new Int32Array(lCap);
  lLen = new Int32Array(lCap);
  lCounts = new Int32Array(lCap);
  for (let i = 0; i < oC.length; i++) {
    const c = oC[i];
    if (c === 0) continue;
    let idx = oH[i] >>> lShift;
    while (lCounts[idx] !== 0) idx = (idx + 1) & lMask;
    lHash[idx] = oH[i]; lStart[idx] = oS[i]; lLen[idx] = oL[i]; lCounts[idx] = c;
  }
}

function addLong(start, len, hash) {
  let idx = hash >>> lShift;
  for (;;) {
    const c = lCounts[idx];
    if (c === 0) {
      if (lDistinct >= lGrowAt) { growLong(); idx = hash >>> lShift; continue; }
      lHash[idx] = hash; lStart[idx] = start; lLen[idx] = len; lCounts[idx] = 1;
      lDistinct++;
      return;
    }
    if (lHash[idx] === hash && lLen[idx] === len) {
      const s = lStart[idx];
      let same = true;
      for (let k = 0; k < len; k++) {
        if (bytes[s + k] !== bytes[start + k]) { same = false; break; }
      }
      if (same) { lCounts[idx] = c + 1; return; }
    }
    idx = (idx + 1) & lMask;
  }
}

// ---- single scan over the bytes ----
let i = 0;
while (i < n) {
  if (bytes[i] <= 32) { i++; continue; }
  const start = i;
  let code = 0, code2 = 0, len = 0, hash = 0;
  while (i < n) {
    const b = bytes[i];
    if (b <= 32) break;
    i++; len++;
    if (len <= 10) {
      code = code * 32 + (b - 96);
    } else if (len <= 16) {
      code2 = code2 * 32 + (b - 96);
    } else if (len === 17) {
      // Start the rolling hash over the 17 bytes seen so far.
      hash = 2166136261 | 0;
      for (let j = start; j < i; j++) hash = Math.imul(hash ^ bytes[j], 2654435761);
    } else {
      hash = Math.imul(hash ^ b, 2654435761);
    }
  }
  if (len > 16) { addLong(start, len, hash); continue; }
  let h = Math.imul(code | 0, 2654435761);
  if (code2 !== 0) h ^= Math.imul(code2, 2246822519);
  let idx = h >>> shift;
  for (;;) {
    const c = counts[idx];
    if (c === 0) {
      if (distinct >= growAt) { growShort(); idx = h >>> shift; continue; }
      keys[idx] = code; keys2[idx] = code2; lens[idx] = len; counts[idx] = 1;
      distinct++;
      break;
    }
    if (keys[idx] === code && keys2[idx] === code2) { counts[idx] = c + 1; break; }
    idx = (idx + 1) & mask;
  }
}

// ---- pass 1: the 10th-highest count (with multiplicity) ----
const topCounts = [];
let minTop = 0;
for (let s = 0; s < cap; s++) {
  const c = counts[s];
  if (c <= minTop) continue;
  let p = topCounts.length;
  if (p === 10) p = 9; else topCounts.push(0);
  while (p > 0 && topCounts[p - 1] < c) { topCounts[p] = topCounts[p - 1]; p--; }
  topCounts[p] = c;
  minTop = topCounts.length === 10 ? topCounts[9] : 0;
}
for (let s = 0; s < lCap; s++) {
  const c = lCounts[s];
  if (c <= minTop) continue;
  let p = topCounts.length;
  if (p === 10) p = 9; else topCounts.push(0);
  while (p > 0 && topCounts[p - 1] < c) { topCounts[p] = topCounts[p - 1]; p--; }
  topCounts[p] = c;
  minTop = topCounts.length === 10 ? topCounts[9] : 0;
}
const threshold = topCounts.length === 0 ? 0 : topCounts[topCounts.length - 1];

// Lexicographic compare of two candidates held as primitives.
// start >= 0 means a long word at bytes[start..start+len); start = -1 a
// short word encoded in code/code2 with the given length.
const POW32 = [1, 32, 1024, 32768, 1048576, 33554432, 1073741824,
  34359738368, 1099511627776, 35184372088832];
function byteAt(code, code2, len, start, pos) {
  if (start >= 0) return bytes[start + pos];
  if (pos < 10) {
    const l1 = len < 10 ? len : 10;
    return (Math.floor(code / POW32[l1 - 1 - pos]) % 32) + 96;
  }
  return (Math.floor(code2 / POW32[len - 1 - pos]) % 32) + 96;
}
function lexLess(aCode, aCode2, aLen, aStart, bCode, bCode2, bLen, bStart) {
  const m = aLen < bLen ? aLen : bLen;
  for (let pos = 0; pos < m; pos++) {
    const x = byteAt(aCode, aCode2, aLen, aStart, pos);
    const y = byteAt(bCode, bCode2, bLen, bStart, pos);
    if (x !== y) return x < y;
  }
  return aLen < bLen;
}

// ---- pass 2: all words above T, plus the lex-smallest words at T ----
// Parallel primitive arrays; equal-at-T selection keeps at most 10 and
// tracks its lex-largest member (the one a smaller candidate replaces).
const gCode = [], gCode2 = [], gLen = [], gStart = [], gCount = [];
const eCode = new Float64Array(10), eCode2 = new Int32Array(10);
const eLen = new Int32Array(10), eStart = new Int32Array(10);
let eN = 0, eWorst = 0;

function considerEqual(code, code2, len, start) {
  if (eN < 10) {
    eCode[eN] = code; eCode2[eN] = code2; eLen[eN] = len; eStart[eN] = start;
    if (eN === 0 || lexLess(eCode[eWorst], eCode2[eWorst], eLen[eWorst], eStart[eWorst],
        code, code2, len, start)) eWorst = eN;
    eN++;
    return;
  }
  if (!lexLess(code, code2, len, start,
      eCode[eWorst], eCode2[eWorst], eLen[eWorst], eStart[eWorst])) return;
  eCode[eWorst] = code; eCode2[eWorst] = code2; eLen[eWorst] = len; eStart[eWorst] = start;
  eWorst = 0;
  for (let k = 1; k < 10; k++) {
    if (lexLess(eCode[eWorst], eCode2[eWorst], eLen[eWorst], eStart[eWorst],
        eCode[k], eCode2[k], eLen[k], eStart[k])) eWorst = k;
  }
}

for (let s = 0; s < cap; s++) {
  const c = counts[s];
  if (c < threshold || c === 0) continue;
  if (c > threshold) {
    gCode.push(keys[s]); gCode2.push(keys2[s]); gLen.push(lens[s]);
    gStart.push(-1); gCount.push(c);
  } else {
    considerEqual(keys[s], keys2[s], lens[s], -1);
  }
}
for (let s = 0; s < lCap; s++) {
  const c = lCounts[s];
  if (c < threshold || c === 0) continue;
  if (c > threshold) {
    gCode.push(0); gCode2.push(0); gLen.push(lLen[s]);
    gStart.push(lStart[s]); gCount.push(c);
  } else {
    considerEqual(0, 0, lLen[s], lStart[s]);
  }
}

// Take the lex-smallest (10 - #above) of the at-threshold selection.
let need = 10 - gCount.length;
if (need > eN) need = eN;
const eqIdx = [];
for (let k = 0; k < eN; k++) eqIdx.push(k);
eqIdx.sort((a, b) => lexLess(eCode[a], eCode2[a], eLen[a], eStart[a],
  eCode[b], eCode2[b], eLen[b], eStart[b]) ? -1 : 1);
for (let k = 0; k < need; k++) {
  const j = eqIdx[k];
  gCode.push(eCode[j]); gCode2.push(eCode2[j]); gLen.push(eLen[j]);
  gStart.push(eStart[j]); gCount.push(threshold);
}

// ---- decode only the winners, sort, write ----
function decode(code, code2, len, start) {
  if (start >= 0) return buf.toString('latin1', start, start + len);
  let out = '';
  const l1 = len < 10 ? len : 10;
  for (let pos = 0; pos < l1; pos++) {
    out += String.fromCharCode((Math.floor(code / POW32[l1 - 1 - pos]) % 32) + 96);
  }
  for (let pos = 10; pos < len; pos++) {
    out += String.fromCharCode((Math.floor(code2 / POW32[len - 1 - pos]) % 32) + 96);
  }
  return out;
}

const winners = [];
for (let k = 0; k < gCount.length; k++) {
  winners.push([decode(gCode[k], gCode2[k], gLen[k], gStart[k]), gCount[k]]);
}
winners.sort((a, b) => (b[1] - a[1]) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

let out = '';
for (const [word, c] of winners) out += word + ' ' + c + '\n';
writeFileSync(outDir + '/' + inName.slice(0, -3) + '.out', out);
