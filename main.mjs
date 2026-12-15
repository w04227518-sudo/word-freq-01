// Fastest top-10 word frequency.
//
// The whole input is read as one Buffer and scanned byte by byte.
// While scanning a word we fold its letters into a single number:
// key = key * 27 + (letter - 'a' + 1). Digits run 1..26, so the
// value is unique for every word, and words up to 11 letters stay
// below 27^11 < 2^53, i.e. exact integers in a double. That lets
// counting avoid allocating a string per occurrence:
//
//   * words of up to 4 letters index a flat Int32Array directly
//     (27^4 slots; the key itself is the address),
//   * words of 5..11 letters go into a custom open-addressing
//     hash table over Float64Array keys / Int32Array counts,
//   * longer words (rare) fall back to a string-keyed Map.
//
// Afterwards only the 10th-largest count is found first, so just
// the handful of words at or above that threshold get decoded back
// to strings and sorted by count desc, then word asc.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from 'node:fs';

// Grading layout: /input holds exactly one <id>.in, the answer goes
// to /output/<id>.out, stdin is closed and stdout is ignored. With
// no /input file (the public sample), read stdin and write stdout.
let inPath = null;
let outPath = null;
try {
  for (const name of readdirSync('/input')) {
    if (name.endsWith('.in')) {
      inPath = '/input/' + name;
      outPath = '/output/' + name.slice(0, name.length - 3) + '.out';
      break;
    }
  }
} catch {
  inPath = null;
  outPath = null;
}

const buf = readFileSync(inPath === null ? 0 : inPath);
const n = buf.length;

// Hash table sized for the input, shrunk for small tests so the
// zero-filled arrays stay cheap; it doubles if it ever fills past
// three quarters, so any number of distinct words is handled.
let bits = 16;
while (bits > 12 && (1 << bits) > n) bits--;
let size = 1 << bits;
let mask = size - 1;
let keys = new Float64Array(size);
let cnts = new Int32Array(size);
let occupied = new Int32Array(size); // slots in use, for the final scan
let occupiedCount = 0;

// Direct-address counts for short words. On tiny inputs a 3-letter
// table (27^3 slots) is enough and cheaper to zero.
const directLen = n > 32768 ? 4 : 3;
const direct = new Int32Array(directLen === 4 ? 531441 : 19683);
const touched = []; // short-word keys seen at least once

const longWords = new Map(); // words longer than 11 letters

let i = 0;
while (i < n) {
  // Skip separators (space, tab, newline, carriage return: all <= 32;
  // letters a-z are all > 32).
  while (i < n && buf[i] <= 32) i++;
  if (i >= n) break;
  const wordStart = i;
  let key = 0;
  while (i < n && buf[i] > 32) {
    key = key * 27 + (buf[i] - 96);
    i++;
  }
  const len = i - wordStart;

  if (len <= directLen) {
    if (direct[key] === 0) touched.push(key);
    direct[key]++;
  } else if (len <= 11) {
    // Mix both halves of the packed key: the low 32 bits mostly
    // describe the last letters, so fold the high part in too,
    // otherwise words sharing a suffix would cluster together.
    let slot = Math.imul((key | 0) ^ ((key * 2.3283064365386963e-10) | 0), 2654435761) >>> (32 - bits);
    for (;;) {
      const existing = keys[slot];
      if (existing === key) {
        cnts[slot]++;
        break;
      }
      if (existing === 0) {
        keys[slot] = key;
        cnts[slot] = 1;
        occupied[occupiedCount++] = slot;
        if (occupiedCount > size - (size >> 2)) {
          // Grow: rehash every occupied slot into a table twice
          // the size, using exactly the same hash as above.
          const oldKeys = keys;
          const oldCnts = cnts;
          const oldOccupied = occupied;
          const oldCount = occupiedCount;
          bits++;
          size = 1 << bits;
          mask = size - 1;
          keys = new Float64Array(size);
          cnts = new Int32Array(size);
          occupied = new Int32Array(size);
          occupiedCount = 0;
          for (let j = 0; j < oldCount; j++) {
            const k = oldKeys[oldOccupied[j]];
            let s = Math.imul((k | 0) ^ ((k * 2.3283064365386963e-10) | 0), 2654435761) >>> (32 - bits);
            while (keys[s] !== 0) s = (s + 1) & mask;
            keys[s] = k;
            cnts[s] = oldCnts[oldOccupied[j]];
            occupied[occupiedCount++] = s;
          }
        }
        break;
      }
      slot = (slot + 1) & mask;
    }
  } else {
    const word = buf.toString('latin1', wordStart, i);
    longWords.set(word, (longWords.get(word) | 0) + 1);
  }
}

// Find the 10th-largest count (or the smallest count when fewer
// than 10 distinct words exist). Only words reaching it can appear
// in the answer, which keeps string decoding to a short list even
// when there are tens of thousands of distinct words. Ties at the
// threshold are all kept as candidates and settled by the sort.
const topCounts = [];
function feedCount(c) {
  if (topCounts.length === 10 && c <= topCounts[9]) return;
  let j = topCounts.length < 10 ? topCounts.length : 9;
  while (j > 0 && topCounts[j - 1] < c) {
    topCounts[j] = topCounts[j - 1];
    j--;
  }
  topCounts[j] = c;
}
for (let j = 0; j < touched.length; j++) feedCount(direct[touched[j]]);
for (let j = 0; j < occupiedCount; j++) feedCount(cnts[occupied[j]]);
for (const c of longWords.values()) feedCount(c);
const threshold = topCounts.length === 10 ? topCounts[9] : 1;

// Decode a packed key back into its word, least significant
// base-27 digit (the last letter) first.
function decode(key) {
  let word = '';
  while (key > 0) {
    const digit = key % 27;
    word = String.fromCharCode(96 + digit) + word;
    key = (key - digit) / 27;
  }
  return word;
}

const candidates = [];
for (let j = 0; j < touched.length; j++) {
  const c = direct[touched[j]];
  if (c >= threshold) candidates.push([decode(touched[j]), c]);
}
for (let j = 0; j < occupiedCount; j++) {
  const slot = occupied[j];
  const c = cnts[slot];
  if (c >= threshold) candidates.push([decode(keys[slot]), c]);
}
for (const [word, c] of longWords) {
  if (c >= threshold) candidates.push([word, c]);
}

candidates.sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));

let out = '';
const limit = candidates.length < 10 ? candidates.length : 10;
for (let j = 0; j < limit; j++) {
  out += candidates[j][0] + ' ' + candidates[j][1] + '\n';
}

if (outPath === null) {
  process.stdout.write(out);
} else {
  try {
    writeFileSync(outPath, out);
  } catch {
    mkdirSync('/output', { recursive: true });
    writeFileSync(outPath, out);
  }
}
