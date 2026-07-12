import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { sanitizeFtsQuery, searchBrain } from '../src/search.js';
import { openDb } from '../src/db.js';
import { reindex } from '../src/reindex.js';

test('sanitizeFtsQuery: quotes each bare token as a literal phrase', () => {
  assert.equal(sanitizeFtsQuery('power-on'), '"power" "on"');
  assert.equal(sanitizeFtsQuery('on/off toggle'), '"on" "off" "toggle"');
  assert.equal(sanitizeFtsQuery('C++ 17'), '"C" "17"');
  assert.equal(sanitizeFtsQuery('wifi-6E'), '"wifi" "6E"');
  assert.equal(sanitizeFtsQuery('morning hub architecture'),
               '"morning" "hub" "architecture"');
  assert.equal(sanitizeFtsQuery('café 日本語'), '"café" "日本語"');
  assert.equal(sanitizeFtsQuery("can't reconnect"), '"can" "t" "reconnect"');
});

test('sanitizeFtsQuery: FTS5 reserved words/operators become literal tokens, never operators', () => {
  assert.equal(sanitizeFtsQuery('cats AND dogs'), '"cats" "AND" "dogs"');
  assert.equal(sanitizeFtsQuery('foo OR bar'), '"foo" "OR" "bar"');
  assert.equal(sanitizeFtsQuery('NOT spam'), '"NOT" "spam"');
  const db = new DatabaseSync(':memory:');
  db.exec("CREATE VIRTUAL TABLE fts USING fts5(text)");
  db.prepare('INSERT INTO fts (text) VALUES (?)').run('cats and dogs or birds not spam');
  const q = db.prepare('SELECT rowid FROM fts WHERE fts MATCH ?');
  for (const s of ['cats AND dogs', 'foo OR bar', 'NOT spam', 'NEAR(a,b)', 'a AND OR NOT b'])
    assert.doesNotThrow(() => q.all(sanitizeFtsQuery(s)), `literal handling of ${JSON.stringify(s)}`);
});

test('sanitizeFtsQuery: returns empty string when no searchable tokens', () => {
  assert.equal(sanitizeFtsQuery('!!! ... ???'), '');
  assert.equal(sanitizeFtsQuery('🔥🔥🔥'), '');
  assert.equal(sanitizeFtsQuery('"" () *^-+/:'), '');
});

test('sanitizeFtsQuery: output never lets punctuation reach FTS5 unquoted', () => {
  const nasty = ['power-on', 'on/off', 'foo:bar', '(paren', 'star*', '^caret',
                 '"unbalanced', 'NEAR(a,b)', 'a AND OR NOT b', 'x y',
                 '“smart quotes”', 'tab\tnl\n', 'a'.repeat(10000)];
  const db = new DatabaseSync(':memory:');
  db.exec("CREATE VIRTUAL TABLE fts USING fts5(text)");
  db.prepare('INSERT INTO fts (text) VALUES (?)').run('power on off toggle');
  const q = db.prepare('SELECT rowid FROM fts WHERE fts MATCH ?');
  for (const s of nasty) {
    const m = sanitizeFtsQuery(s);
    if (m) assert.doesNotThrow(() => q.all(m), `query ${JSON.stringify(s)}`);
  }
});

test('sanitizeFtsQuery: plain multi-word queries keep identical rows AND bm25 scores', () => {
  const db = new DatabaseSync(':memory:');
  db.exec("CREATE VIRTUAL TABLE fts USING fts5(text)");
  const ins = db.prepare('INSERT INTO fts (text) VALUES (?)');
  for (const t of ['morning hub architecture overview',
                   'the morning routine drives hub architecture decisions',
                   'architecture of the voice hub in the morning',
                   'hub only mention', 'morning only mention']) ins.run(t);
  const q = db.prepare(
    'SELECT rowid, bm25(fts) AS s FROM fts WHERE fts MATCH ? ORDER BY s, rowid');
  for (const query of ['morning hub architecture', 'hub', 'Morning HUB']) {
    assert.deepEqual(q.all(sanitizeFtsQuery(query)), q.all(query),
                     `equivalence for ${JSON.stringify(query)}`);
  }
});

test('searchBrain: hyphen/operator queries no longer throw and still match (BM25 path)', async () => {
  const root = mkdtempSync(join(tmpdir(), 'fts-fix-'));
  try {
    writeFileSync(join(root, 'device.md'),
      '# Device\n\nThe power-on sequence and on/off toggle for the always-on multi-device hub.\n');
    const db = openDb(join(root, '.remember', 'index.db'));
    await reindex({ db, root, model: 'test-model' });
    for (const query of ['power-on', 'always-on multi-device', 'on/off hub']) {
      const { results } = await searchBrain({ db, embedder: null, query });
      assert.ok(results.length > 0, `expected rows for ${JSON.stringify(query)}`);
      assert.match(results[0].path, /device\.md$/);
    }
    // All-punctuation query: no crash, empty results, not an exception.
    const { results } = await searchBrain({ db, embedder: null, query: '+++ ---' });
    assert.equal(results.length, 0);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
