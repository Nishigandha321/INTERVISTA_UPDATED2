const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const dataPath = path.join(__dirname, "..", "data", "coding_questions.json");
const scriptPath = path.join(__dirname, "..", "static", "coding", "coding.js");
const catalogue = JSON.parse(fs.readFileSync(dataPath, "utf8"));

class Element {
  constructor(tagName = "div") {
    this.tagName = tagName;
    this.children = [];
    this.listeners = new Map();
    this.attributes = {};
    this.value = "";
    this.textContent = "";
    this.className = "";
    this.hidden = false;
    this.open = false;
  }
  addEventListener(name, callback) {
    const callbacks = this.listeners.get(name) || [];
    callbacks.push(callback);
    this.listeners.set(name, callbacks);
  }
  dispatch(name) {
    for (const callback of this.listeners.get(name) || []) callback({ target: this });
  }
  replaceChildren(...children) { this.children = children; }
  append(...children) { this.children.push(...children); }
  add(child) { this.children.push(child); }
  setAttribute(name, value) { this.attributes[name] = value; }
  matches(selector) { return selector === "details" && this.tagName === "details"; }
  scrollIntoView() {}
  focus() {}
}

function createCataloguePage() {
  const ids = [
    "coding-error", "execution-status", "run-code", "submit-code", "language-select",
    "test-results", "monaco-editor", "question-browser", "question-list", "question-count",
    "question-search", "topic-filter", "difficulty-filter", "clear-question-search",
    "reset-question-filters",
  ];
  const elements = new Map(ids.map((id) => [id, new Element(id.endsWith("filter") ? "select" : "div")]));
  elements.get("question-search").value = "";
  const document = {
    getElementById: (id) => elements.get(id) || null,
    createElement: (tagName) => new Element(tagName),
  };
  const window = {
    location: { search: "", hash: "" },
    addEventListener() {},
  };
  const context = {
    document,
    window,
    URLSearchParams,
    Option: class extends Element {
      constructor(label, value) { super("option"); this.textContent = label; this.value = value; }
    },
    fetch: async () => ({ ok: true, json: async () => catalogue }),
    console,
  };
  vm.runInNewContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
  return { elements };
}

function createSolvePage(question) {
  const ids = [
    "coding-error", "execution-status", "run-code", "submit-code", "language-select",
    "test-results", "monaco-editor", "coding-workspace", "question-title", "question-position",
    "question-difficulty", "question-topic", "question-description", "question-constraints",
    "question-input-format", "question-output-format", "question-examples", "attempt-progress",
    "execution-counter",
  ];
  const elements = new Map(ids.map((id) => [id, new Element(id === "coding-workspace" ? "section" : "div")]));
  elements.get("language-select").value = "cpp";
  const document = {
    body: { dataset: { questionId: String(question.id) } },
    getElementById: (id) => elements.get(id) || null,
    createElement: (tagName) => new Element(tagName),
  };
  const window = { location: { assign() {} }, addEventListener() {} };
  const editor = {
    value: "",
    getValue() { return this.value; },
    setValue(value) { this.value = value; },
    getModel() { return {}; },
    onDidChangeModelContent() {},
  };
  const monaco = { editor: { create: () => editor, setModelLanguage() {} } };
  const context = {
    document,
    window,
    URLSearchParams,
    Option: class extends Element {},
    fetch: async () => ({
      ok: true,
      json: async () => ({
        attempt_id: 77,
        attempt_execution_count: 0,
        submission_count: 0,
        submission_limit: 2,
        question_order: 1,
        total_questions: 1,
        question,
        saved_results: [],
      }),
    }),
    require: (_modules, loaded) => loaded(),
    monaco,
    sessionStorage: { getItem: () => null, setItem() {} },
    console,
  };
  vm.runInNewContext(fs.readFileSync(scriptPath, "utf8"), context, { filename: scriptPath });
  return { elements };
}

async function loadedPage() {
  const page = createCataloguePage();
  await new Promise((resolve) => setImmediate(resolve));
  return page;
}

function visibleIds(list) {
  const ids = [];
  const visit = (node) => {
    if (node.tagName === "a" && node.href) {
      const match = node.href.match(/\/coding\/solve\/(\d+)/);
      if (match) ids.push(Number(match[1]));
    }
    for (const child of node.children || []) visit(child);
  };
  visit(list);
  return ids;
}

test("populates topic and difficulty controls from all loaded question records", async () => {
  const { elements } = await loadedPage();
  const topics = elements.get("topic-filter").children;
  const difficulties = elements.get("difficulty-filter").children;
  assert.equal(topics.length, 19);
  assert.deepEqual(topics.slice(1).map((option) => option.textContent).sort(),
    [...new Set(catalogue.map((question) => question.topic))].sort());
  assert.deepEqual(difficulties.map((option) => option.textContent),
    ["All Difficulties", "Easy", "Medium", "Hard"]);
});

test("filters visible groups by title, description, topic and difficulty, and resets", async () => {
  const { elements } = await loadedPage();
  const search = elements.get("question-search");
  const topic = elements.get("topic-filter");
  const difficulty = elements.get("difficulty-filter");
  const list = elements.get("question-list");

  search.value = "Product Except Self";
  search.dispatch("input");
  assert.deepEqual(visibleIds(list), [80]);

  search.value = "zero-based indices in increasing order";
  search.dispatch("input");
  assert.deepEqual(visibleIds(list), [1]);

  search.value = "no such coding problem";
  search.dispatch("input");
  assert.equal(visibleIds(list).length, 0);
  assert.match(list.children[0].textContent, /No questions match/);

  search.value = "";
  topic.value = "Arrays";
  topic.dispatch("change");
  const arraysIds = visibleIds(list);
  assert.ok(arraysIds.length > 0);
  assert.ok(arraysIds.every((id) => catalogue.find((question) => question.id === id).topic === "Arrays"));

  difficulty.value = "Easy";
  difficulty.dispatch("change");
  const arraysEasyIds = visibleIds(list);
  assert.ok(arraysEasyIds.length > 0);
  assert.ok(arraysEasyIds.every((id) => {
    const question = catalogue.find((candidate) => candidate.id === id);
    return question.topic === "Arrays" && question.difficulty === "Easy";
  }));

  search.value = "Maximum";
  elements.get("clear-question-search").dispatch("click");
  assert.equal(search.value, "");
  assert.deepEqual(visibleIds(list), arraysEasyIds);

  elements.get("reset-question-filters").dispatch("click");
  assert.equal(topic.value, "");
  assert.equal(difficulty.value, "");
  assert.equal(visibleIds(list).length, 150);
});

test("renders every supplied example with its own heading and explanation", async () => {
  const question = catalogue[34];
  const { elements } = createSolvePage(question);
  await new Promise((resolve) => setImmediate(resolve));
  const cards = elements.get("question-examples").children;
  assert.equal(cards.length, question.examples.length);
  assert.equal(cards[0].children[0].textContent, "Example 1");
  assert.equal(cards[1].children[0].textContent, "Example 2");
  assert.ok(cards.every((card) => card.children.some((child) => child.className === "question-example-explanation")));
});
