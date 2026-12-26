(() => {
  const api = async (url, options = {}) => {
    const response = await fetch(url, {
      credentials: "same-origin",
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    });
    let data = {};
    try { data = await response.json(); } catch (_) {}
    if (!response.ok) {
      const error = new Error(data.detail || "The coding request could not be completed.");
      error.status = response.status;
      error.data = data;
      throw error;
    }
    return data;
  };

  const errorBox = document.getElementById("coding-error");
  const statusBox = document.getElementById("execution-status");
  const runButton = document.getElementById("run-code");
  const submitButton = document.getElementById("submit-code");
  const languageSelect = document.getElementById("language-select");
  const resultsBox = document.getElementById("test-results");
  const editorNode = document.getElementById("monaco-editor");
  const browser = document.getElementById("question-browser");
  const questionList = document.getElementById("question-list");
  const questionCount = document.getElementById("question-count");
  const searchInput = document.getElementById("question-search");
  const topicFilter = document.getElementById("topic-filter");
  const difficultyFilter = document.getElementById("difficulty-filter");
  const workspace = document.getElementById("coding-workspace");
  const savedCode = new Map();
  let questionBank = [];
  let selectedQuestionId = null;
  let editor = null;
  let attempt = null;
  let activeQuestion = null;
  let currentLanguage = "cpp";
  let busy = false;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }
  function clearError() { errorBox.hidden = true; errorBox.textContent = ""; }
  function setBusy(value) {
    busy = value;
    runButton.disabled = value;
    submitButton.disabled = value;
    languageSelect.disabled = value;
  }
  function text(id, value) { document.getElementById(id).textContent = value || ""; }
  function draftStorageKey(questionId, language) { return `intervista-coding-draft:${questionId}:${language}`; }
  function readDraft(questionId, language) {
    try { return sessionStorage.getItem(draftStorageKey(questionId, language)); }
    catch (_) { return null; }
  }
  function saveDraft(questionId, language, source) {
    savedCode.set(`${questionId}:${language}`, source);
    try { sessionStorage.setItem(draftStorageKey(questionId, language), source); }
    catch (_) { /* The in-memory draft still survives within this page. */ }
  }

  function renderQuestion(payload) {
    activeQuestion = payload;
    const q = payload.question;
    text("question-title", q.title);
    text("question-position", `QUESTION ${payload.question_order} OF ${payload.total_questions || attempt?.total_questions || 2}`);
    text("question-difficulty", q.difficulty);
    text("question-topic", q.topic);
    text("question-description", q.description);
    text("question-constraints", q.constraints);
    text("question-input-format", q.input_format);
    text("question-output-format", q.output_format);
    renderExamples(q.examples || []);
    text("attempt-progress", `Question ${payload.question_order} of ${payload.total_questions || attempt?.total_questions || 1}`);
    const selectedLanguage = payload.language || "cpp";
    currentLanguage = selectedLanguage;
    languageSelect.value = selectedLanguage;
    text("execution-counter", `${payload.submission_count ?? 0} / ${payload.submission_limit ?? 2} submissions`);
    const code = savedCode.get(`${q.id}:${selectedLanguage}`) ?? readDraft(q.id, selectedLanguage) ?? payload.saved_source_code
      ?? (selectedLanguage === "cpp" ? q.starter_code_cpp : q.starter_code_python);
    if (editor) {
      editor.setValue(code);
      monaco.editor.setModelLanguage(editor.getModel(), selectedLanguage === "cpp" ? "cpp" : "python");
    }
    saveDraft(q.id, selectedLanguage, code);
    renderResults(payload.saved_results || []);
    statusBox.textContent = "";
  }

  function renderResults(results) {
    if (!results || !results.length) {
      resultsBox.innerHTML = '<p class="muted-copy">Run your code to see per-test results.</p>';
      return;
    }
    resultsBox.replaceChildren(...results.map((item) => {
      const row = document.createElement("div");
      row.className = `test-result ${item.passed ? "passed" : "failed"}`;
      const title = document.createElement("strong");
      title.textContent = `Test ${item.test_number} — ${item.status}`;
      row.append(title);
      if (item.execution_time !== null && item.execution_time !== undefined) {
        const meta = document.createElement("span");
        meta.textContent = `${item.execution_time} s${item.memory === null || item.memory === undefined ? "" : ` · ${item.memory} KB`}`;
        row.append(meta);
      }
      if (item.status === "Wrong Answer") {
        const expected = document.createElement("pre");
        expected.textContent = `Expected:\n${item.expected_output ?? ""}`;
        row.append(expected);
        const output = document.createElement("pre");
        output.textContent = `Your Output:\n${item.stdout || "(no output)"}`;
        row.append(output);
        const reason = document.createElement("p");
        reason.textContent = "Reason: Output does not match the expected format/value.";
        row.append(reason);
      } else if (item.stdout) {
        const output = document.createElement("pre");
        output.textContent = `Your Output:\n${item.stdout}`;
        row.append(output);
      }
      if (item.stderr) {
        const error = document.createElement("pre");
        error.textContent = item.stderr;
        row.append(error);
      }
      if (item.compiler_warning) {
        const warning = document.createElement("pre");
        warning.textContent = `Compiler warning:\n${item.compiler_warning}`;
        row.append(warning);
      }
      return row;
    }));
  }

  function renderExamples(examples, targetId = "question-examples") {
    const container = document.getElementById(targetId);
    if (!container) return;
    if (!examples.length) {
      container.textContent = "No example is available.";
      return;
    }
    container.replaceChildren(...examples.map((example, index) => {
      const item = document.createElement("div");
      item.className = "question-example";
      const heading = document.createElement("strong");
      heading.textContent = `Example ${index + 1}`;
      const inputLabel = document.createElement("span");
      inputLabel.textContent = "Input";
      const input = document.createElement("pre");
      input.textContent = example.input;
      const outputLabel = document.createElement("span");
      outputLabel.textContent = "Output";
      const output = document.createElement("pre");
      output.textContent = example.output;
      const explanation = document.createElement("p");
      explanation.className = "question-example-explanation";
      explanation.textContent = example.explanation || "The output follows the stated problem rules.";
      item.append(heading, inputLabel, input, outputLabel, output, explanation);
      return item;
    }));
  }

  function submissionBody() {
    return {
      attempt_id: attempt.attempt_id,
      question_id: activeQuestion.question.id,
      language: languageSelect.value,
      source_code: editor.getValue(),
      // No tests, expected outputs, or scores are sent by the browser.
    };
  }

  function updateExecutionState(data) {
    renderResults(data.results || []);
    text("execution-counter", `${data.submission_count ?? activeQuestion.submission_count ?? 0} / ${data.submission_limit ?? activeQuestion.submission_limit ?? 2} submissions`);
  }

  async function runCode() {
    if (busy || !activeQuestion) return;
    clearError();
    setBusy(true);
    statusBox.textContent = "Evaluating your code against the server-side test suite…";
    try {
      const data = await api("/api/coding/run", { method: "POST", body: JSON.stringify(submissionBody()) });
      updateExecutionState(data);
      statusBox.textContent = data.message || "Evaluation complete. Submit this result or revise your code for the remaining submission.";
    } catch (error) {
      if (error.data?.results) {
        updateExecutionState(error.data);
        const resultsCompleted = error.data.results.length === 3 && error.data.results.every(
          (item) => item.status && item.status !== "Not Run" && item.status !== "Execution Provider Error"
        );
        if (resultsCompleted && !error.data.incomplete) {
          statusBox.textContent = `Run completed. ${error.message}`;
          return;
        }
      }
      showError(error.message);
      statusBox.textContent = "Run did not complete.";
    } finally { setBusy(false); }
  }

  async function submitCode() {
    if (busy || !activeQuestion) return;
    clearError();
    setBusy(true);
    statusBox.textContent = "Submitting this question…";
    try {
      const data = await api("/api/coding/submit", { method: "POST", body: JSON.stringify(submissionBody()) });
      updateExecutionState(data);
      if (data.can_retry) {
        statusBox.textContent = data.message || "Some tests failed. Revise your code and use your second submission.";
        return;
      }
      if (data.completed) {
        statusBox.textContent = "Coding Round complete. Opening your report…";
        window.location.assign(data.result_url);
        return;
      }
      attempt = { ...attempt, ...data };
      renderQuestion(data.next);
      statusBox.textContent = "Question saved.";
    } catch (error) {
      if (error.data?.results) updateExecutionState(error.data);
      showError(error.message);
      statusBox.textContent = "This question has not been finalized.";
    } finally { setBusy(false); }
  }

  function setEditorLanguage(nextLanguage) {
    if (!editor || !activeQuestion) return;
    saveDraft(activeQuestion.question.id, currentLanguage, editor.getValue());
    const starter = nextLanguage === "cpp" ? activeQuestion.question.starter_code_cpp : activeQuestion.question.starter_code_python;
    const nextCode = savedCode.get(`${activeQuestion.question.id}:${nextLanguage}`)
      ?? readDraft(activeQuestion.question.id, nextLanguage) ?? starter;
    editor.setValue(nextCode);
    monaco.editor.setModelLanguage(editor.getModel(), nextLanguage === "cpp" ? "cpp" : "python");
    currentLanguage = nextLanguage;
    saveDraft(activeQuestion.question.id, nextLanguage, nextCode);
  }

  function initializeEditor() {
    return new Promise((resolve, reject) => {
      if (typeof require !== "function") {
        reject(new Error("Monaco Editor could not be loaded. Check the network connection and retry."));
        return;
      }
      require(["vs/editor/editor.main"], () => {
        editor = monaco.editor.create(editorNode, {
          value: "",
          language: "cpp",
          theme: "vs-dark",
          automaticLayout: true,
          minimap: { enabled: false },
          lineNumbers: "on",
          tabSize: 4,
          insertSpaces: true,
          detectIndentation: false,
          autoIndent: "full",
          formatOnPaste: true,
          formatOnType: true,
          fontSize: 14,
          lineHeight: 22,
          wordWrap: "bounded",
          wordWrapColumn: 96,
          wrappingIndent: "indent",
          scrollBeyondLastLine: false,
        });
        editor.onDidChangeModelContent(() => {
          if (activeQuestion && languageSelect) {
            saveDraft(activeQuestion.question.id, languageSelect.value, editor.getValue());
          }
        });
        resolve();
      }, () => reject(new Error("Monaco Editor could not be loaded. Check the network connection and retry.")));
    });
  }

  async function startAttempt() {
    if (editor && activeQuestion) saveDraft(activeQuestion.question.id, languageSelect.value, editor.getValue());
    attempt = await api("/api/coding/attempt/start", {
      method: "POST",
      body: JSON.stringify({ question_id: selectedQuestionId }),
    });
    if (attempt.is_complete) {
      window.location.assign(`/coding/attempt/${attempt.attempt_id}/result`);
      return;
    }
    renderQuestion(attempt);
    setBusy(false);
    document.getElementById("attempt-progress").hidden = false;
  }

  function renderQuestionList() {
    const term = (searchInput?.value || "").trim().toLocaleLowerCase();
    const topicValue = topicFilter?.value || "";
    const difficultyValue = difficultyFilter?.value || "";
    const filtered = questionBank.filter((item) => {
      const searchableText = [item.title, item.topic, item.description]
        .filter(Boolean)
        .join(" ")
        .toLocaleLowerCase();
      return (!topicValue || String(item.topic || "").trim().toLocaleLowerCase() === topicValue.toLocaleLowerCase())
        && (!difficultyValue || String(item.difficulty || "").trim().toLocaleLowerCase() === difficultyValue.toLocaleLowerCase())
        && (!term || searchableText.includes(term));
    });
    const groups = new Map();
    filtered.forEach((item) => {
      const topic = item.topic || "Other";
      if (!groups.has(topic)) groups.set(topic, []);
      groups.get(topic).push(item);
    });
    if (questionCount) questionCount.textContent = `${filtered.length} matching ${filtered.length === 1 ? "question" : "questions"} · ${groups.size} topics`;
    questionList.replaceChildren(...[...groups.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([topic, questions]) => {
      const section = document.createElement("details");
      section.className = "question-topic-group";
      section.id = `coding-topic-${topic.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}`;
      const heading = document.createElement("h3");
      heading.className = "question-topic-heading";
      heading.textContent = topic;
      const count = document.createElement("span");
      count.className = "topic-question-count";
      count.textContent = `${questions.length} ${questions.length === 1 ? "question" : "questions"}`;
      const summary = document.createElement("summary");
      summary.className = "question-topic-summary";
      summary.append(heading, count);
      const list = document.createElement("ul");
      list.className = "question-topic-list";
      questions.forEach((item) => {
        const row = document.createElement("li");
        row.className = "question-row";
        const details = document.createElement("div");
        details.className = "question-row-details";
        const title = document.createElement("strong");
        title.textContent = item.title;
        const difficulty = document.createElement("span");
        difficulty.className = `question-row-difficulty difficulty-${(item.difficulty || "unknown").toLowerCase()}`;
        difficulty.textContent = item.difficulty || "Difficulty not set";
        details.append(title, difficulty);
        const solve = document.createElement("a");
        solve.className = "question-solve-link";
        const topicSlug = section.id;
        solve.href = `/coding/solve/${encodeURIComponent(item.id)}?topic=${encodeURIComponent(topicSlug)}`;
        solve.textContent = "Solve";
        row.append(details, solve);
        list.append(row);
      });
      section.append(summary, list);
      return section;
    }));
    if (!filtered.length) {
      const empty = document.createElement("p");
      empty.className = "catalogue-empty-state";
      empty.setAttribute("role", "status");
      empty.textContent = questionBank.length ? "No questions match your search and filters. Try another search or reset the filters." : "No coding questions are available.";
      questionList.append(empty);
    }
    const topicToOpen = new URLSearchParams(window.location.search).get("topic") || window.location.hash.slice(1);
    if (topicToOpen) {
      const target = document.getElementById(topicToOpen);
      if (target?.matches("details")) {
        target.open = true;
        target.scrollIntoView({ block: "center", behavior: "smooth" });
      }
    }
  }

  async function loadQuestionBank() {
    try {
      const response = await api("/api/coding/questions");
      const records = Array.isArray(response) ? response : Array.isArray(response?.questions) ? response.questions : [];
      questionBank = records.filter((item) => item && typeof item === "object").map((item) => ({
        ...item,
        topic: String(item.topic || "").trim().replace(/\s+/g, " "),
        difficulty: String(item.difficulty || "").trim().replace(/\s+/g, " "),
        title: String(item.title || "").trim(),
        description: String(item.description || "").trim(),
      }));
      const topicByKey = new Map();
      questionBank.forEach((item) => {
        if (item.topic) topicByKey.set(item.topic.toLocaleLowerCase(), item.topic);
      });
      const topics = [...topicByKey.values()].sort((a, b) => a.localeCompare(b));
      topicFilter.replaceChildren(new Option("All Topics", ""));
      topics.forEach((topic) => topicFilter.add(new Option(topic, topic)));

      const difficultyOrder = ["Easy", "Medium", "Hard"];
      const difficultyByKey = new Map();
      questionBank.forEach((item) => {
        if (item.difficulty) difficultyByKey.set(item.difficulty.toLocaleLowerCase(), item.difficulty);
      });
      const difficulties = [...difficultyByKey.values()]
        .sort((a, b) => difficultyOrder.indexOf(a) - difficultyOrder.indexOf(b) || a.localeCompare(b));
      difficultyFilter.replaceChildren(new Option("All Difficulties", ""));
      difficulties.forEach((difficulty) => difficultyFilter.add(new Option(difficulty, difficulty)));
      renderQuestionList();
    } catch (error) {
      showError(error.message);
    }
  }

  if (workspace && !workspace.hidden) {
    selectedQuestionId = Number(document.body.dataset.questionId);
    runButton.addEventListener("click", runCode);
    submitButton.addEventListener("click", submitCode);
    languageSelect.addEventListener("change", (event) => setEditorLanguage(event.target.value));
    initializeEditor()
      .then(startAttempt)
      .catch((error) => showError(error.message));
  } else if (browser) {
    [searchInput, topicFilter, difficultyFilter].forEach((control) => control?.addEventListener("input", renderQuestionList));
    topicFilter?.addEventListener("change", renderQuestionList);
    difficultyFilter?.addEventListener("change", renderQuestionList);
    document.getElementById("clear-question-search")?.addEventListener("click", () => { searchInput.value = ""; renderQuestionList(); searchInput.focus(); });
    document.getElementById("reset-question-filters")?.addEventListener("click", () => { searchInput.value = ""; topicFilter.value = ""; difficultyFilter.value = ""; renderQuestionList(); });
    loadQuestionBank();
  }
  window.addEventListener("beforeunload", () => {
    if (editor && activeQuestion) saveDraft(activeQuestion.question.id, languageSelect.value, editor.getValue());
  });
})();
