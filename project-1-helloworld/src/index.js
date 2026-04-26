require("langsmith/langchain");
const express = require("express");
const { ChatOllama } = require("@langchain/ollama");
const {
  ChatPromptTemplate,
  MessagesPlaceholder,
} = require("@langchain/core/prompts");
const { StringOutputParser } = require("@langchain/core/output_parsers");
const { JsonOutputParser } = require("@langchain/core/output_parsers");
const { RunnableWithMessageHistory } = require("@langchain/core/runnables");
const { Chroma } = require("@langchain/community/vectorstores/chroma");
const {
  ChatMessageHistory,
} = require("@langchain/community/stores/message/in_memory");
const { OllamaEmbeddings } = require("@langchain/ollama");
const { agentExecutor } = require("./agent");
const { graphReady } = require("./graph.js");
const { graph9Ready } = require("./graph9.js");
const { startReview, approveReview, pendingReviews } = require("./review.js");
const app = express();
const PORT = 3000;
const model = new ChatOllama({
  baseUrl: process.env.OLLAMA_BASE_URL || "http://localhost:11434",
  model: "llama3.1",
});
const sessionStore = new Map();

function getSessionHistory(sessionId) {
  let history = sessionStore.get(sessionId);
  if (!history) {
    history = new ChatMessageHistory();
    sessionStore.set(sessionId, history);
  }
  return history;
}

app.use(express.json());

const chatPrompt = ChatPromptTemplate.fromMessages([
  ["system", "You are a helpful assistant."],
  new MessagesPlaceholder("history"),
  ["human", "{input}"],
]);
const chatChain = chatPrompt.pipe(model).pipe(new StringOutputParser());
const chatWithHistory = new RunnableWithMessageHistory({
  runnable: chatChain,
  getMessageHistory: getSessionHistory,
  inputMessagesKey: "input",
  historyMessagesKey: "history",
});

app.post("/chat", async (req, res) => {
  try {
    const { message } = req.body;
    const rawSessionId = req.headers["x-session-id"];
    const sessionId = Array.isArray(rawSessionId)
      ? rawSessionId[0]
      : rawSessionId || "default";
    const reply = await chatWithHistory.invoke(
      { input: message },
      { configurable: { sessionId } }
    );
    res.json({ reply });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

const analyzePrompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a senior software engineer. Analyze the provided GitHub repository information and answer questions about it concisely and technically.",
  ],
  [
    "human",
    "Repository URL: {url}\n\nDescription: {description}\n\nQuestion: {question}",
  ],
]);
// This chain is lazy: it only describes execution and does nothing until .invoke() is called.
const analyzeChain = analyzePrompt.pipe(model).pipe(new StringOutputParser());
const analyzeJsonPrompt = ChatPromptTemplate.fromMessages([
  [
    "system",
    "You are a senior software engineer. Analyze the provided GitHub repository information and answer questions about it concisely and technically. Always respond with a valid JSON object only, no markdown, no explanation.",
  ],
  [
    "human",
    'Repository URL: {url}\n\nDescription: {description}\n\nQuestion: {question}\n\nRespond with this exact JSON shape: {{ "answer": "...", "confidence": "high|medium|low", "tags": ["..."] }}',
  ],
]);
const analyzeJsonChain = analyzeJsonPrompt
  .pipe(model)
  .pipe(new JsonOutputParser());

app.post("/analyze", async (req, res) => {
  try {
    const { url, description, question } = req.body;
    const result = await analyzeChain.invoke({ url, description, question });
    res.json({ reply: result });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/analyze-json", async (req, res) => {
  try {
    const { url, description, question } = req.body;
    const result = await analyzeJsonChain.invoke({ url, description, question });
    res.json(result);
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/ask", async (req, res) => {
  // Wrap the whole handler so any failure returns a JSON error instead of crashing the process.
  try {
    // Read the user's natural-language question from the JSON body (Express already parsed JSON via express.json()).
    const { question } = req.body;
    // Chroma server URL (e.g. http://chromadb:8000) — required because we must know where the vector DB lives.
    const chromaUrl = process.env.CHROMA_URL;
    // Fail fast with a clear message if the app is misconfigured.
    if (!chromaUrl) {
      throw new Error("CHROMA_URL environment variable is required.");
    }

    // Embeddings client: turns text into vectors using Ollama's embedding model (must be pulled in Ollama first).
    const embeddings = new OllamaEmbeddings({
      // Use the Ollama "nomic-embed-text" embedding model to generate vector representations (see ingest.js).
      model: "nomic-embed-text",
      baseUrl: process.env.OLLAMA_BASE_URL || "http://localhost:11434",
    });

    // Connect to an existing Chroma collection created during ingestion (same name as ingest.js).
    const vectorStore = await Chroma.fromExistingCollection(embeddings, {
      collectionName: "lugo-docs",
      url: chromaUrl,
    });
    // Retrieve the top-k most similar document chunks to the question (k=4 per your RAG settings).
    const docs = await vectorStore.similaritySearch(question, 4);
    // Flatten retrieved chunks into one prompt-friendly string (each chunk separated by a blank line).
    const context = docs.map((doc) => doc.pageContent).join("\n\n");

    // Prompt template: system rules + injected context; human message is the actual user question.
    const ragPrompt = ChatPromptTemplate.fromMessages([
      [
        "system",
        "You are a helpful assistant. Answer only using the provided context. If the answer is not present in the context, say so honestly.\n\nContext:\n{context}",
      ],
      ["human", "{question}"],
    ]);
    // LCEL chain: format prompt -> call chat model (llama3) -> parse model output to a plain string.
    const ragChain = ragPrompt.pipe(model).pipe(new StringOutputParser());
    // Run the chain with the assembled context + question variables.
    const answer = await ragChain.invoke({ context, question });

    // Return only the final answer string to the client.
    res.json({ answer });
  } catch (error) {
    // Normalize unknown thrown values into a safe string for the error response.
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    // Standard JSON error shape with HTTP 500 for operational failures (Chroma down, model missing, etc.).
    res.status(500).json({ error: errorMessage });
  }
});

app.post('/agent', async (req, res) => {
  const { message } = req.body;
  if (!message) return res.status(400).json({ error: 'message required' });

  try {
    const result = await agentExecutor.invoke({ input: message });
    res.json({
      input: message,
      output: result.output,
      // intermediate_steps shows each tool call + result — useful for debugging
      steps: result.intermediateSteps?.map(([action, observation]) => ({
        tool: action.tool,
        input: action.toolInput,
        result: observation,
      })),
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/graph-agent", async (req, res) => {
  const { message, threadId = "default" } = req.body;

  try {
    const graph = await graphReady;
    const result = await graph.invoke(
      { messages: [{ role: "user", content: message }] },
      { configurable: { thread_id: threadId } }
    );
    const lastMessage = result.messages[result.messages.length - 1];
    res.json({ reply: lastMessage.content });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post("/review/start", async (req, res) => {
  try {
    const { threadId, message } = req.body;

    void startReview(threadId, message).catch((err) => {
      console.error("Review start failed:", err);
    });

    res.status(202).json({ status: "pending", threadId });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.get("/review/:threadId", async (req, res) => {
  try {
    const review = pendingReviews.get(req.params.threadId);
    if (!review) {
      return res.status(404).json({ error: "not found" });
    }

    res.status(200).json({ status: "pending", draft: review.draft });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/approve/:threadId", async (req, res) => {
  try {
    const messages = await approveReview(req.params.threadId, req.body.approved);
    res.status(200).json({ status: "approved", messageCount: messages.length });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.post("/research", async (req, res) => {
  try {
    const { threadId, topic } = req.body;
    const graph = await graph9Ready;
    const result = await graph.invoke(
      { topic },
      { configurable: { thread_id: threadId } }
    );

    res.status(200).json({
      topic: result.topic,
      summary: result.summary,
      iterations: result.iterations,
      feedback: result.feedback,
    });
  } catch (error) {
    const errorMessage =
      error instanceof Error ? error.message : "Unknown error";
    res.status(500).json({ error: errorMessage });
  }
});

app.listen(PORT, () => {
  console.log(`Server listening on port ${PORT}`);
});
