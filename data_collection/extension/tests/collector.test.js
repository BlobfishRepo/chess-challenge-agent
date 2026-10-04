const test = require("node:test");
const assert = require("node:assert/strict");
const {
  BADGE_CLASS,
  MARK_CLASS,
  clearCollectionInState,
  forgetVideoInState,
  importKnownIntoState,
  markKnownVideoCards,
  normalizeState,
  parseKnownVideoIds,
  recordVideoInState
} = require("../shared.js");

const ID_A = "abcdefghijk";
const ID_B = "lmnopqrstuv";

class FakeClassList {
  constructor() { this.values = new Set(); }
  toggle(name, enabled) { enabled ? this.values.add(name) : this.values.delete(name); }
  contains(name) { return this.values.has(name); }
}

class FakeBadge {
  constructor() { this.className = ""; this.parent = null; }
  setAttribute() {}
  remove() {
    if (this.parent) this.parent.children = this.parent.children.filter((item) => item !== this);
  }
}

class FakeAnchor {
  constructor(href, isThumbnail = true) {
    this.href = href;
    this.isThumbnail = isThumbnail;
    this.card = null;
    this.classList = new FakeClassList();
    this.children = [];
    this.ownerDocument = { createElement: () => new FakeBadge() };
  }
  querySelectorAll() { return this.children.filter((item) => item.className === BADGE_CLASS); }
  matches() { return this.isThumbnail; }
  querySelector(selector) {
    if (selector === "img") return this.isThumbnail ? {} : null;
    return null;
  }
  closest() { return this.card; }
  appendChild(child) { child.parent = this; this.children.push(child); }
}

class FakeCard {
  constructor(thumbnail) { this.thumbnail = thumbnail; }
  querySelector() { return this.thumbnail; }
}

class FakeRoot {
  constructor(anchors = []) { this.anchors = anchors; }
  querySelectorAll() { return this.anchors; }
}

test("collecting adds to the buffer and known history without duplicates", () => {
  const initial = { collectionMode: true, videos: [], knownVideoIds: [] };
  const first = recordVideoInState(initial, { videoId: ID_A, title: "First" }, "now");
  const second = recordVideoInState(first.state, { videoId: ID_A, title: "Updated" }, "later");
  assert.equal(first.added, true);
  assert.equal(first.knownAdded, true);
  assert.equal(second.added, false);
  assert.deepEqual(second.state.knownVideoIds, [ID_A]);
  assert.equal(second.state.videos.length, 1);
});

test("clearing the export buffer preserves known history", () => {
  const state = recordVideoInState(
    { collectionMode: true, videos: [], knownVideoIds: [] },
    { videoId: ID_A },
    "now"
  ).state;
  const cleared = clearCollectionInState(state);
  assert.deepEqual(cleared.videos, []);
  assert.deepEqual(cleared.knownVideoIds, [ID_A]);
});

test("existing buffer records migrate into knownVideoIds", () => {
  const migrated = normalizeState({ videos: [{ videoId: ID_A }, { videoId: ID_A }] });
  assert.deepEqual(migrated.knownVideoIds, [ID_A]);
  assert.equal(migrated.videos.length, 2);
});

test("known imports canonicalize extra parameters and ignore duplicates", () => {
  const parsed = parseKnownVideoIds(
    `https://www.youtube.com/watch?v=${ID_A}&t=30&list=abc\nhttps://youtu.be/${ID_A}?si=x\n${ID_B}\n`
  );
  assert.deepEqual(parsed, [ID_A, ID_B]);
  const result = importKnownIntoState({ knownVideoIds: [ID_A] }, parsed);
  assert.equal(result.found, 2);
  assert.equal(result.imported, 1);
  assert.equal(result.alreadyKnown, 1);
  assert.deepEqual(result.state.knownVideoIds, [ID_A, ID_B]);
});

test("forgetting a video removes it from both the buffer and known history", () => {
  const result = forgetVideoInState({
    collectionMode: true,
    videos: [{ videoId: ID_A }, { videoId: ID_B }],
    knownVideoIds: [ID_A, ID_B]
  }, ID_A);
  assert.equal(result.removed, true);
  assert.deepEqual(result.state.videos, [{ videoId: ID_B }]);
  assert.deepEqual(result.state.knownVideoIds, [ID_B]);
});

test("all duplicate cards are marked and repeated processing adds one badge each", () => {
  const first = new FakeAnchor(`https://www.youtube.com/watch?v=${ID_A}`);
  const second = new FakeAnchor(`https://www.youtube.com/watch?v=${ID_A}&t=10`);
  const root = new FakeRoot([first, second]);
  markKnownVideoCards(root, new Set([ID_A]));
  markKnownVideoCards(root, new Set([ID_A]));
  for (const anchor of [first, second]) {
    assert.equal(anchor.classList.contains(MARK_CLASS), true);
    assert.equal(anchor.children.length, 1);
  }
});

test("a title watch link resolves and marks its card thumbnail", () => {
  const thumbnail = new FakeAnchor("https://www.youtube.com/", true);
  const title = new FakeAnchor(`https://www.youtube.com/watch?v=${ID_A}`, false);
  title.card = new FakeCard(thumbnail);
  markKnownVideoCards(new FakeRoot([title]), new Set([ID_A]));
  assert.equal(thumbnail.classList.contains(MARK_CLASS), true);
  assert.equal(title.classList.contains(MARK_CLASS), false);
  assert.equal(thumbnail.children.length, 1);
});

test("a dynamically inserted card is marked on the next batched processing pass", () => {
  const root = new FakeRoot();
  markKnownVideoCards(root, new Set([ID_A]));
  const inserted = new FakeAnchor(`https://www.youtube.com/watch?v=${ID_A}`);
  root.anchors.push(inserted);
  markKnownVideoCards(root, new Set([ID_A]));
  assert.equal(inserted.classList.contains(MARK_CLASS), true);
  assert.equal(inserted.children.length, 1);
});
